# SPDX-License-Identifier: Apache-2.0
import torch


class OffloadReader:
    """A read-only member of the MemFabric independent-owner pool."""

    def __init__(self, model, revision, endpoint, world_size, rank, capacity):
        from memfabric_hybrid import offload
        from shared_engram_aicpu_owner import make_config, require_ok, synchronized_phase
        from shared_engram_layout import load_layout

        self.device = torch.device("npu", torch.npu.current_device())
        layout = load_layout(model, revision)
        self.layers = {layer.layer: layer for layer in layout.layers}
        config = make_config("a3", self.device.index, world_size, f"tcp://{endpoint}")
        config.rank_id = rank
        self.pool = offload.Offload()
        try:
            _, owners = self.pool.join(config, False)
            require_ok(self.pool.synchronize(layout.identity), "checkpoint layout agreement")
            self.grid = layout.grid(len(owners))
            config.reserve_size = self.grid.reserve_bytes(world_size)
            config.alloc_size = 0
            require_ok(self.pool.initialize(config), "initialize")
            with synchronized_phase(self.pool, "table_ready"):
                for layer in layout.layers:
                    if layer.weight.dtype != "I8" or layer.scale.dtype not in ("F32", "F8_E8M0"):
                        raise ValueError(f"Unsupported A3 Offload storage for layer {layer.layer}: "
                                         f"{layer.weight.dtype}/{layer.scale.dtype}")
                self.owners = torch.tensor(owners, dtype=torch.int64, device=self.device)
                self.buffer = torch.empty((capacity, self.grid.entry_bytes), dtype=torch.uint8, device=self.device)
                require_ok(self.pool.register_memory(self.buffer.data_ptr(), self.buffer.numel()), "register_memory")
                require_ok(self.pool.register_entry_table(self.grid.entry_bytes, self.grid.rows_per_slot), "entry table")
        except BaseException:
            self.pool.uninitialize()
            raise

    def lookup(self, table, indices, out, *, cpu_ids=None):
        from shared_engram_aicpu_owner import require_ok

        layer = self.layers[table.checkpoint_layer_id]
        rows = indices[:, table.head_start : table.head_start + table.part_n_hash_cols].reshape(-1).long()
        valid = (rows >= table.vocab_start_idx) & (rows < table.vocab_end_idx)
        rows = torch.where(valid, rows, 0)
        for start in range(0, rows.numel(), self.buffer.size(0)):
            batch = rows[start : start + self.buffer.size(0)]
            ids = self.grid.gather_ids(layer.layer, batch, self.owners)
            count = torch.full((1,), batch.numel(), dtype=torch.int32, device=self.device)
            require_ok(self.pool.entry_gather(self.buffer, ids, count, self.device), "entry_gather")
            packed = self.buffer[: batch.numel()]
            codes = packed[:, : layer.weight.row_bytes].contiguous().view(torch.int8)
            scales = packed[:, layer.weight.row_bytes : layer.weight.row_bytes + layer.scale.row_bytes]
            if layer.scale.dtype == "F8_E8M0":
                scales = torch.where(
                    scales == 255,
                    float("nan"),
                    torch.ldexp(torch.ones_like(scales, dtype=torch.float32), scales.int() - 127),
                )
            else:
                scales = scales.contiguous().view(torch.float32)
            values = (codes.float().reshape(*scales.shape, table.block_size) * scales.unsqueeze(-1)).flatten(1)
            out.view(-1, table.dim)[start : start + batch.numel()].copy_(
                torch.where(valid[start : start + batch.numel(), None], values, 0)
            )

    def close(self):
        from shared_engram_aicpu_owner import require_ok

        if self.pool is not None:
            try:
                torch.npu.synchronize(self.device)
                require_ok(self.pool.synchronize("reads_done"), "reads_done")
            finally:
                self.pool.uninitialize()
                self.pool = None
