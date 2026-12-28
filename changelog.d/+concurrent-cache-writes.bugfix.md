Fixed calls sometimes failing when several for the same derivation arrived at once and
a step it reads from had to be recomputed. Those calls now wait for one run of that step
and share its result.
