def discount_return_effect(ctx):
    "Effect of a discount on the return rate: overall, and adjusted for product category."
    rows = ctx.input("orders").rows

    def rate(rs):
        return sum(int(r["returned"]) for r in rs) / len(rs)

    cats = sorted({r["category"] for r in rows})

    def gap(rs):
        return rate([r for r in rs if float(r["discount"]) > 0]) - rate(
            [r for r in rs if float(r["discount"]) == 0]
        )

    adjusted = sum(
        gap([r for r in rows if r["category"] == c])
        * sum(r["category"] == c for r in rows)
        for c in cats
    ) / len(rows)
    return [
        {
            "orders": len(rows),
            "raw_gap": round(gap(rows), 4),
            "category_adjusted_gap": round(adjusted, 4),
        }
    ]
