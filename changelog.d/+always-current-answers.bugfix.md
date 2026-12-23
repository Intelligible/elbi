The first call after a derivation's data or code changed returned the earlier result and
refreshed in the background, so an agent could report an old number as today's. A call now
waits for the recompute, and returns an error if it fails, instead of serving the earlier
result. The first call after a change to a slow derivation therefore takes longer; a client
that times out can call again and pick up the same run.
