# Q-Learning in Asymmetric Multiplayer Trust Games on Hypergraphs

The paper directory contains the anonymous manuscript, its LaTeX source and six figures. The first two are schematics. Figures 3 through 6 are quantitative and can be regenerated. The manuscript uses one source with two typesetting modes. From paper/ run either command twice with pdfLaTeX and an installation of IEEEtran, amsmath, amssymb, graphicx and cite.

~~~bash
pdflatex trust_dynamics.tex
pdflatex -jobname=trust_full '\def\FullDerivation{1}\input{trust_dynamics.tex}'
~~~

The default mode combines intermediate derivation steps. The extended mode displays the original 55 equation numbers. Cross-references use the numbering of the selected version.

## Check the included results

Run these commands from the extracted archive root before any regeneration. The first command uses the GNU checksum utility. The audit uses the standard library. The tests need NumPy. Python 3.14.4 and NumPy 2.3.5 are the reference simulation environment.

~~~bash
sha256sum --check SHA256SUMS
python3 -B -m experiments.audit paper/trust_dynamics.tex
OPENBLAS_NUM_THREADS=1 python3 -B -m unittest discover -s test -v
~~~

See [experiments/README.md](experiments/README.md) for the full rebuild order, random streams, graph definitions, uncertainty estimates, figure commands and file conventions. The complete results include 5,952 discrete simulated trajectories sampled at the specified times or observation windows. Deterministic integrations, interval certificates, exhaustive action enumerations, 45 derivative checks, 1,000 random graph instances and reruns are separate. The audit recomputes the 39 numerical rows of Tables II through VI. The archive contains no external datasets. Keep an untouched copy of the archive when rebuilding.
