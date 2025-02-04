# Reference MATLAB implementations (third-party)

These are the original MATLAB codes released by the algorithms' authors. They
are kept here unchanged (only the folder names were shortened) so that the
Python ports in [`../metaheuristics`](../metaheuristics) can be checked line by
line against them. Each folder keeps its original BSD licence.

| Folder | Algorithm | Authors / source | Licence |
|---|---|---|---|
| `BKA/` | Black-winged Kite Algorithm | J. Wang, W. Wang, X. Hu et al., *Artificial Intelligence Review* 57, 98 (2024), doi:[10.1007/s10462-024-10723-4](https://doi.org/10.1007/s10462-024-10723-4) | BSD, © 2024 Wenchuan Wang |
| `GWO/` | Grey Wolf Optimizer | S. Mirjalili, S. M. Mirjalili, A. Lewis, *Adv. Eng. Softw.* 69 (2014) 46-61, doi:[10.1016/j.advengsoft.2013.12.007](https://doi.org/10.1016/j.advengsoft.2013.12.007) | BSD, © Seyedali Mirjalili |
| `ALO/` | Ant Lion Optimizer | S. Mirjalili, *Adv. Eng. Softw.* 83 (2015) 80-98, doi:[10.1016/j.advengsoft.2015.01.010](https://doi.org/10.1016/j.advengsoft.2015.01.010) | BSD, © Seyedali Mirjalili |

Run any of them in MATLAB/Octave with `main.m` from inside its folder.

Differences between these files and the Python ports (and why they matter) are
documented in the module docstrings, e.g.
[`metaheuristics/bwka.py`](../metaheuristics/bwka.py).
