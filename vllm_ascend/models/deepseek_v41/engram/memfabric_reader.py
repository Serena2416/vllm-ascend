# SPDX-License-Identifier: Apache-2.0
import json
from contextlib import ExitStack
from datetime import timedelta

import numpy as np
import torch
from vllm.logger import init_logger

from .shared_rdma import EngramCapacityError, RemoteReader, checkpoint_metadata

logger = init_logger(__name__)


def _check(rc, operation):
    if rc != 0:
        raise RuntimeError(f"MemFabric Engram {operation} failed, rc={rc}")


def _read_owners(config, identity):
    owners = []
    for rank, endpoint in enumerate(config.endpoints):
        host, port = endpoint.rsplit(":", 1)
        store = torch.distributed.TCPStore(
            host,
            int(port),
            world_size=None,
            is_master=False,
            timeout=timedelta(seconds=config.timeout_seconds or 120),
            wait_for_workers=False,
        )
        info = json.loads(store.get("pool"))
        if (info["rank"], info["count"], info["identity"], info["soc"]) != (
            rank,
            len(config.endpoints),
            identity,
            config.backend.upper(),
        ):
            raise ValueError(f"MemFabric owner {endpoint} does not match shard {rank}, checkpoint or device")
        if owners and info["pool"] != owners[0]["pool"]:
            raise ValueError(f"MemFabric owner {endpoint} has a different pool configuration")
        owners.append(info)
    return owners


class MemfabricReader:
    """Read an immutable standalone_engram pool without contributing worker DRAM."""

    copy_hashes = staticmethod(RemoteReader.copy_hashes)

    def __init__(self, model, config, capacity):
        metadata = checkpoint_metadata(model, memfabric=True)
        owners = _read_owners(config, metadata["identity"])
        self.tables = metadata["tables"]
        self.width = max(spec["row_bytes"] for spec in self.tables.values())
        self.rows_per_slot = 0
        for spec in self.tables.values():
            spec["base"] = self.rows_per_slot
            spec["shard_rows"] = (spec["rows"] + len(owners) - 1) // len(owners)
            self.rows_per_slot += spec["shard_rows"]
        if self.rows_per_slot > 0xFFFFFFFF or self.rows_per_slot * len(owners) > 1 << 32:
            raise ValueError("MemFabric Engram grid exceeds the 32-bit gather ID range")
        stride = ((self.rows_per_slot * self.width + (1 << 30) - 1) >> 30) << 30
        self.capacity = capacity
        self.device = torch.device("npu", torch.npu.current_device())
        self.mapped = config.backend == "a3"
        self.last_use = None
        size = (capacity * self.width + 4095) // 4096 * 4096
        raw = torch.empty(size + 4096, dtype=torch.uint8, device=self.device)
        offset = -raw.data_ptr() % 4096
        self.buffer = raw[offset : offset + size]
        with ExitStack() as stack:
            if self.mapped:
                self._open_mapped(stack, owners, stride)
            else:
                self._open_bm(stack, owners, stride, config.backend)
            self.resources = stack.pop_all()
        logger.info(
            "Attached MemFabric Engram reader on %s to %s, rows/slot=%d, row bytes=%d",
            self.device,
            config.endpoints,
            self.rows_per_slot,
            self.width,
        )

    def _open_mapped(self, stack, owners, stride):
        from memfabric_hybrid import offload

        cfg = offload.OffloadConfig()
        cfg.scene = offload.Scene.SHARED
        cfg.executor = offload.Executor.MTE
        cfg.device_id = self.device.index
        cfg.world_size = len(owners) + 1
        cfg.rank_id = len(owners)
        cfg.alloc_size = 0
        cfg.reserve_size = stride
        self.pool = offload.Offload()
        self.pool.initialize_standalone(cfg, [bytes.fromhex(s) for owner in owners for s in owner["slices"]])
        stack.callback(self.pool.uninitialize)
        if self.pool.get_mapped_pool() != (owners[0]["pool"]["base"], stride):
            raise RuntimeError("MemFabric mapped pool differs from the published layout")
        _check(self.pool.register_entry_table(self.width, self.rows_per_slot), "register_entry_table")

    def _open_bm(self, stack, owners, stride, backend):
        import memfabric_hybrid as mf

        bm = mf.bm
        settings = owners[0]["pool"]
        _check(mf.initialize(), "initialize")
        stack.callback(mf.uninitialize)
        cfg = bm.BmConfig()
        cfg.auto_ranking = True
        cfg.start_store = False
        _check(bm.initialize(settings["store"], settings["world"], self.device.index, cfg), "bm.initialize")
        stack.callback(bm.uninitialize)
        if not len(owners) <= bm.bm_rank_id() < settings["world"]:
            raise RuntimeError(f"Unexpected MemFabric reader rank {bm.bm_rank_id()}")
        self.pool = bm.create2(
            id=0,
            local_dram_size=0,
            max_dram_size=stride,
            data_op_type=bm.BmDataOpType.DEVICE_URMA if backend == "a5" else bm.BmDataOpType.DEVICE_RDMA,
            enable_56bits_gva=True,
            deployment_mode=bm.BmDeploymentMode.STANDALONE,
        )
        if self.pool is None:
            raise RuntimeError(f"MemFabric BM create failed: {mf.get_last_err_msg()}")
        stack.callback(self.pool.destroy)
        ptr = self.buffer.data_ptr()
        _check(self.pool.register(ptr, self.buffer.numel()), "register")
        stack.callback(lambda: _check(self.pool.unregister(ptr), "unregister"))
        _check(self.pool.join(), "join")
        stack.callback(lambda: _check(self.pool.leave(), "leave"))
        self.bases = np.array(
            [self.pool.peer_rank_ptr(i, bm.BmMemType.HOST) for i in range(len(owners))], dtype=np.uint64
        )
        if not self.bases.all():
            raise RuntimeError("Missing MemFabric owner DRAM mapping")
        self.copy_type = bm.BmCopyType.G2L

    def lookup(self, table, indices, out, *, cpu_ids=None):
        from vllm_ascend.ops.triton.engram_lookup import dequantize_packed_engram

        spec = self.tables[str(table.checkpoint_layer_id)]
        if cpu_ids is None:
            cpu_ids = indices[:, table.head_start : table.head_start + table.part_n_hash_cols].cpu().numpy()
        ids = cpu_ids.reshape(-1)
        count = len(ids)
        if count == 0:
            return
        if count > self.capacity:
            raise EngramCapacityError(f"MemFabric Engram lookup needs {count} rows, capacity={self.capacity}")
        valid = (ids >= table.vocab_start_idx) & (ids < table.vocab_end_idx) & (ids < spec["rows"])
        ranks, rows = np.divmod(np.where(valid, ids, 0).astype(np.int64, copy=False), spec["shard_rows"])
        rows += spec["base"]
        if self.last_use is not None:
            self.last_use.synchronize()
        if self.mapped:
            global_ids = torch.from_numpy(ranks * self.rows_per_slot + rows).to(self.device)
            length = torch.tensor([count], dtype=torch.int32, device=self.device)
            _check(self.pool.entry_gather(self.buffer, global_ids, length, self.device), "entry_gather")
        else:
            src = self.bases[ranks] + (rows * self.width).astype(np.uint64)
            dest = self.buffer.data_ptr() + np.arange(count, dtype=np.uint64) * self.width
            _check(
                self.pool.copy_data_batch(src.tolist(), dest.tolist(), [self.width] * count, count, self.copy_type),
                "copy_data_batch",
            )
        packed = self.buffer[: count * self.width]
        if self.width != spec["row_bytes"]:
            packed = packed.view(count, self.width)[:, : spec["row_bytes"]].contiguous().view(-1)
        dequantize_packed_engram(packed, out, count, spec["row_bytes"], spec["scale_dtype"], spec["code_dtype"])
        self.last_use = torch.npu.Event()
        self.last_use.record(torch.npu.current_stream())
        if not valid.all():
            out.view(count, -1).masked_fill_(torch.from_numpy(~valid).to(self.device)[:, None], 0)

    def close(self):
        if self.last_use is not None:
            self.last_use.synchronize()
            self.last_use = None
        self.resources.close()
        self.buffer = None
