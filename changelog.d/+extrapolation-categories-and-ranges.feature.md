`verify_extrapolation` checked categorical features: a text query value had to match
a level the data contained exactly, and the numeric features were then checked on the
rows at that level, so a value common overall but unseen at that level was unsound. A
new `ranges` argument took each feature's true training range or levels, for when the
rows were only a sample; it applied at every level, and the check for an unseen
combination still used the rows. A malformed `ranges` entry or query value, or fewer
than 30 rows at the queried levels, returned inconclusive with a note saying why.
