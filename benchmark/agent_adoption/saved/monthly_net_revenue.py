def monthly_net_revenue(ctx):
    "Net revenue per month, excluding returned orders."
    out = {}
    for r in ctx.input("orders").rows:
        if int(r["returned"]) == 0:
            out[r["date"][:7]] = out.get(r["date"][:7], 0) + float(r["amount"])
    return [{"month": m, "net_revenue": round(v, 2)} for m, v in sorted(out.items())]
