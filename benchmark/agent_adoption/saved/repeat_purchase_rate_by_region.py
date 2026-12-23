def repeat_purchase_rate_by_region(ctx):
    "Repeat-purchase rate by region: share of customers with 2 or more orders."
    counts = {}
    for r in ctx.input("orders").rows:
        key = (r["region"], r["customer_id"])
        counts[key] = counts.get(key, 0) + 1
    out = []
    for region in sorted({k[0] for k in counts}):
        ns = [n for k, n in counts.items() if k[0] == region]
        out.append(
            {
                "region": region,
                "customers": len(ns),
                "repeat_rate": round(sum(n >= 2 for n in ns) / len(ns), 4),
            }
        )
    return out
