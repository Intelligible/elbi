Passing both `ttl` and `expire` to `cache.auto` is deprecated and raises a `FutureWarning`:
a value past its `ttl` is recomputed before it is served, so `expire` is never reached.
`expire` on its own is still a hard ceiling on a value's age, and is now enforced when the
inputs have not changed, as documented. A server restart no longer extends either one.
