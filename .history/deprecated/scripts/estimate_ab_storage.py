"""协作 A/B 供数的候选位分配。按逻辑容量计费，不使用宿主 ABI 结构体尺寸。"""
from common.experiment import ROOT, write_csv


def fifo(depth):
    # Read index plus occupancy. Write index is derived.
    return (depth - 1).bit_length() + depth.bit_length()


def estimate(name, request, response, ages, pipe, row4=True):
    result = []

    def add(scope, item, count, bits, kind="control"):
        result.append(dict(config=name, scope=scope, kind=kind, item=item, count=count,
                           unit_bits=bits, total_bits=count*bits))

    def data(scope, item, count, width):
        add(scope, item, count, width, "payload")

    # 16 per-operand directional links. Fixed SW32 requests are aligned lines.
    assert response % 8 == 0
    returned = response // 8
    data("core", "block", 3*64, 256)
    data("core", "partition_a", 4*3*8, 256)
    data("core", "panel_b", 8*3*8, 256)
    data("core", "responses", 16*returned, 256)
    # stage + epoch + stripe + row + collector panel + generation
    add("core", "request_route", 16*request, 2+1+3+3+2+1)
    add("core", "request_age", 16*request, ages)
    add("core", "request_fifo", 16, fifo(request))
    add("core", "response_route", 16*returned, 2+1+3)
    add("core", "response_fifo", 16, fifo(returned))
    add("core", "rotating_start", 1, 4)
    if pipe:
        # Valid bit also reserves one line of response credit.
        add("core", "pending_grant", 16, 1+12)

    # Conservative implementation estimates, not C++ container storage.
    # One stage per tile. 512-word issue/fill cursors, <=160 line deliveries.
    add("core", "stage_valid_epoch_command_tile_sent_fill_left", 3, 1+1+1+5+10+10+8)
    add("core", "stage_pairwise_order", 1, 3)
    add("core", "stripe_base_valid_logical", 3*8, 16+1+3)
    add("core", "undispatched_panels", 3, 16)
    add("core", "a_owners_per_partition", 3*4, 1+2+3)
    add("core", "b_receiver_scoreboard", 3*4*8, 4)
    add("core", "a_slot_valid_epoch_users_row_ready", 4*3, 1+1+3+8)
    # 9 contexts, fixed work assignment. No C/D state or arithmetic frame tags.
    add("core", "context_valid_epoch_stage_stripes_owner_producer", 8*9, 1+1+3+6+2+1)
    add("core", "panel_valid_epoch_context_a_slot_owner", 8*3, 1+1+5+2+1)
    add("core", "panel_b_ready", 8*3, 8)
    add("core", "panel_request_return_counters", 8*3, 4+4+5)
    add("core", "panel_admitted_remaining", 8*3, 4+4)
    add("core", "panel_release_links", 8, 2*3+fifo(2)+12*5+fifo(12))
    # Explicit rank for the 12 in-flight batch slots, six root sent bits.
    add("core", "batch_valid_order_panel_tile_sent", 8*12, 1+4+3+3+6)
    add("core", "batch_link", 8, 2*(5+3+3)+fifo(2))

    # Optional wider boundary, from the SMEM bus up to the DP input links.
    # SMEM response address reconstructed from slot, ordinal and stripe base.
    add("ingress", "smem_request_word_address_tag", 128, 16+2+1+9)
    add("ingress", "smem_response_tag", 128, 2+1+9)
    add("ingress", "smem_fifos", 2, fifo(128))
    data("ingress", "smem_return", 128, 32)
    for operand, roots, leaves in (("a", 4, 2), ("b", 2, 4)):
        # Root link, binary tree (including internal leaf queues), output links.
        queues = 8*roots*(1+(2*leaves-1)+leaves)
        data("broadcast", operand+"_links_and_nodes", queues*2, 256)
        add("broadcast", operand+"_fifo_state", queues, fifo(2))

    # These structural counts are per SM. They do not belong in the bit sum.
    logic = dict(config=name, register_bits=4*24*256, banks_per_partition=4 if row4 else 8,
                 entries_per_bank=6 if row4 else 3, read_mux2_bits=4*(8*5 if row4 else 8*2+8)*256,
                 write_mux2_bits=4*(4 if row4 else 8)*3*256, block_return_mux2_bits=16*7*256,
                 compare_nodes=8*15 if ages else 0, priority_bits=ages+4 if ages else 0,
                 age_counters=16*request if ages else 0)
    return result, logic


def main():
    out = ROOT / "docs/experiments/ab_feasibility"
    out.mkdir(exist_ok=True, parents=True)
    rows, totals, logic = [], [], []
    for args in (("base", 16, 32, 5, False), ("row8", 16, 32, 5, False, False),
                 ("pipe", 16, 32, 5, True), ("pipe24", 16, 24, 5, True),
                 ("q8", 8, 32, 5, False), ("q4", 4, 32, 5, False),
                 ("age3", 16, 32, 3, False), ("rr64", 16, 64, 0, False)):
        items, gates = estimate(*args)
        rows.extend(items)
        logic.append(gates)
        fields = {f"{scope}_{kind}_bits": sum(i["total_bits"] for i in items
                                              if i["scope"] == scope and i["kind"] == kind)
                  for scope in ("core", "ingress", "broadcast") for kind in ("payload", "control")}
        bits = sum(fields.values())
        assert fields["broadcast_payload_bits"] == 24*8192
        totals.append(dict(config=args[0], **fields, total_bits=bits, total_KiB=round(bits/8192, 4)))
    write_csv(out/"fields.csv", rows)
    write_csv(out/"storage.csv", totals)
    write_csv(out/"logic.csv", logic)


if __name__ == "__main__":
    main()
