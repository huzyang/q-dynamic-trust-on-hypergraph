# Fixed versus varied partners

From the repository root, use Python with NumPy. The reference environment was Python 3.14.4 with NumPy 2.3.5. No external data are needed.

```bash
python3 -B -m unittest discover -s test -v
python3 -B -m experiments.overlap
python3 -B -m experiments.overlap_summary
```

The commands regenerate files under `outputs/overlap/`. Archive that directory before changing parameters. The run metadata include the base seed, solver check, initial law, package versions and SHA-256 hashes of the simulation inputs and trajectory file. Graph labels in the CSV use `fixed` and `rotating` for fixed and varied investor partners across groups. The hypergraphs are static.

Each row in `paths.csv` identifies a checkpoint in one independent replicate pair by M, eps, time and rep. The family column distinguishes the two members. Both receive the same initial draw and random uniforms. The MSE columns average squared Euclidean distances from matched reference Q-vectors within a role. The x and y columns average policy probabilities before action sampling. Reference columns are expectations over the prescribed initial law.

In `summary.csv`, delta is fixed minus rotating. SE uses the sample standard deviation across runs or paired differences divided by the square root of the number of pairs. Filter time = 2 and multiply the mse_i means, paired difference and its SE by 1000 to reconstruct Table II. The x_error2 and y_error2 columns measure squared errors of role averages against the transport solution.

## Independent population, degree and initial-law comparisons

Run from the repository root with the same simulation environment as above. The plotting step uses Matplotlib (tested with 3.11.2). It can run in a separate environment.

~~~bash
python3 -B -m unittest discover -s test -v
python3 -B -m experiments.validation
python3 -B -m experiments.validation_summary
python3 -B -m experiments.plot_initial
~~~

The scripts regenerate files in outputs/validation. Copy the original output directory before changing the design. The summary checks the hashes recorded in run.json. The figure uses the already summarized CSV files. The optional --audit switch loads the panel alignment checker when available on PYTHONPATH. The manuscript includes a copy of initial.pdf as figures/initial_dispersion.pdf. No randomness enters the plotting step.

The design crosses M = 17, 51, 153 with k = 4, 8, 16 for w = 3 and two dispersed roles. Each graph has 2M investors, M trustees and Mk fixed groups. A separate crossing at M = 51 and k = 16 varies w and the initial law. The refinement checks use 40, 160 and 640 rounds on the same slow-time interval of length four. Duplicate settings are simulated once. There are 24 configurations with 48 independent runs each. Partner labels are built deterministically, so uncertainty measures variation over initial draws and subsequent actions on the given graph. Results need not generalize to other hypergraph ensembles.

- spread 0 places both roles at zero, 1 disperses both, 2 disperses investors alone, 3 disperses trustees alone. The two single-role controls were added after examining the joint and zero-dispersion results. These are exploratory contrasts.
- The same M and run index give identical initial sign labels. Matching both M and step count also matches the uniforms for paired action draws across degree, w and initial-law treatments. Disparate M values and disparate step counts are not analyzed as paired contrasts.
- paths.csv has one row per configuration, checkpoint, role and replicate. atoms.csv contains the deterministic reference locations. Indices 0, 1 denote investor atoms and 2, 3 trustee atoms. The first atom in each role has the nonpositive initial first coordinate.
- W1 compares the empirical Q-law to the two reference atoms with population weights. Wsample uses the same locations with the initial sampled weights. Wweight measures the distance between those two targets. These distances are not additive. mse is the per-agent squared Euclidean error averaged across the given role. abs_bias is the absolute error in the run-level mean policy.
- summary.csv reports means and standard errors over 48 runs. contrasts.csv uses paired run differences versus k = 4, w = 1 or spread = 0, as indicated by change. Interaction means both dispersed minus investors only minus trustees only plus neither. Do not treat time points, agents, or reused simulation trajectories as independent replicates.
- Figure 3a,b display all nine checkpoints for the spread 0 and 1 groups at M = 51, k = 16, w = 3 and 160 steps. Panels c,d show all three dispersion contrasts at time 4 across all tested w at this size, degree and step. The separate design and step-refinement observations are retained in the CSVs. Table III filters summary.csv to time 4, w = 3, spread = 1, steps = 160 and uses all nine size-degree cells.

## Stationary laws and local stability

Run from the repository root with Python and NumPy. The figure additionally needs Matplotlib. Keep standard Python assertions enabled for all checks.

~~~bash
python3 -B -m unittest discover -s test -v
python3 -B -m experiments.stability
python3 -B -m experiments.sensitivity
python3 -B -m experiments.plot_stability
~~~

The first experiment regenerates the three-root check, the homogeneous spectra and two deterministic perturbation paths. The certificate can also be run using only the standard library with python3 -B -m experiments.certify. Results go to outputs/equilibria. Parameter selection followed exploratory work. There are no stochastic confidence intervals for these deterministic calculations.

- cover.csv is a partition of [0,1] up to shared boundaries. Exclude rows use the strict sign of x minus (1-x) times exp(30U). Monotone rows use the sign of C to determine monotonicity of the log-odds equation, then the signs at the endpoints. Zero in the two endpoint fields of an exclude row means that the endpoint was not needed. certificate.json gives outward enclosures after refinement. Arithmetic uses exact decimal inputs, directed rounding and one representable step on each side of correctly rounded exponentials. The constants are specific to this example. Do not use the fixed upper bracket for a different game.
- response.csv gives a 1001-point plotting grid. Root counts do not depend on this grid. spectra.csv records all four eigenvalues for each of three roots over 1101 ratios, always with trustee speed fixed to one. Table IV takes ratios 0.2 and 1.0. Frequency is the absolute imaginary part of an eigenvalue with maximal real part.
- perturb.csv records every tenth step of the 6000-step reference integrator, with two equal atoms per role. W1_I and W1_T are distances to the corresponding point masses. Figure 4 uses all response points, the complete high-root spectral curve, and both trajectories. Panel c divides the sum of distances by its initial value before taking the base-ten logarithm. All distances are strictly positive. The plot does not establish a periodic orbit.
- run.json records the main experiment and its hashes. The separate sensitivity.csv comes from experiments/sensitivity.py. This local calculation fixes group composition at (2,1), r at 0.5 and investor inverse temperature at 0.5. At w = 1 it compares two trustee inverse temperatures using three finite-difference steps and direct binomial sums.
- The optional plot switch --audit runs the alignment check when audit_panel_alignment is on PYTHONPATH. Copy stability.pdf to the manuscript figures folder after changing plotted data. Figure 4 is distinct from the finite-population validation in Figure 3.

## Group size, local composition and global shares

Run these modules in order from the repository root. Use the same Python and NumPy versions as for the overlap experiments. Only the last command uses Matplotlib. The commands replace their own files under outputs/composition.

~~~bash
python3 -B -m experiments.composition
python3 -B -m experiments.composition_summary
python3 -B -m experiments.composition_checks
python3 -B -m experiments.plot_composition
~~~

The main grid has eight deterministic graphs, three trustee inverse temperatures and three w values with 32 runs per cell (2,304 trajectories). There are 264 vertices and mean hyperdegree eight. No pair of vertices shares more than one group. Role-specific degrees follow from the incidence counts and can change as the population shares change. The global-share comparison cannot isolate a population-share effect at fixed role degrees.

- graphs.csv reports the design. The equal series increases both counts together. Compare local1 and local3 with equal2 to change the local composition. Compare global1 and global2 with equal2 to change global shares. These comparisons reuse the same equal2 data.
- runs.csv gives the post-update probability averages for steps 1201 through 1600 with step size 0.02. reference.csv reports the equilibrium, local derivatives, deterministic averages on the same observation grid and maximum absolute probability change on that grid upon halving the integrator step. The grid is shared across all graphs with the same local counts. run.json records the settings, versions and SHA-256 hashes.
- summary.csv gives means and standard errors. contrasts.csv uses within-replicate changes from w = 0.8 to 1.2. The slope columns are local derivatives at w = 1. Multiply dx by 100 to recover Table V in percentage points. Figure 5a evaluates the equilibrium derivative directly. Panel b uses the equal series in contrasts.csv.
- checks.csv and checks_summary.csv contain two targeted follow-ups with fresh streams, each with 48 replicates. checks.json records their provenance. The peak check uses equal4 and the calculated threshold. The two steps and three w values give 288 trajectories. The delay check uses local3 and trustee inverse temperature six, selected for the largest absolute investment contrast discrepancy against equilibrium. It follows 96 trajectories through time 128. Each reported window covers the preceding eight units, excluding its left endpoint. Panels c and d use these summaries. Panel c also evaluates the equilibrium curve directly.
- Common uniforms pair the w values only within the same graph, inverse temperature, step and replicate. Standard errors use the sample standard deviation of paired contrasts divided by the square root of the replicate count. Windows on the same path are dependent. The two peak contrasts use the same baseline. The simulations assess finite-time behavior on these graphs.
- A second run in a separate directory reproduced all nine CSV and JSON files byte for byte. Plot generation uses no random samples. With audit_panel_alignment on PYTHONPATH the optional --audit switch checks the panel layout. The manuscript uses figures/composition.pdf copied from this output directory.

## Fixed-graph stability and persistent groups

From the repository root, regenerate the stationary certificate first if it is absent. Keep assertions enabled. Python and NumPy suffice through the summary and follow-up. The final plotting command uses Matplotlib. The numerical environment used above also applies here.

~~~bash
export OPENBLAS_NUM_THREADS=1
python3 -B -m experiments.certify
python3 -B -m unittest discover -s test -v
python3 -B -m experiments.quartets
python3 -B -m experiments.quartets_summary
python3 -B -m experiments.polarized
python3 -B -m experiments.plot_quartets
~~~

The quartet and polarized runs use up to eight and four local processes, respectively, with spawn. Random streams depend on the design and are independent of execution order. Repeating these commands replaces the corresponding outputs. A second run in a clean directory with the same environment and input certificate reproduced all ten analysis, metadata and data files byte for byte. The individual trajectories in the repeat do not count as extra samples.

The construction uses M = 11. Within each of eight classes, the class index and the vertex index start at zero. The first four classes are investors. Both graphs are static. In the fixed graph the same investor quartet participates in every one of its games. In the varied graph an investor meets every investor from the other three classes exactly once. All investor-trustee pairs occur once on both graphs. The game uses w = 1.5, r = 0.8 and inverse temperatures 30 and 1. Trustee speed is one. A change in the investor speed changes its learning rate even when the common step stays fixed.

### Homogeneous starts

- outputs/quartets/paths.csv records the nine observation times for each of 768 trajectories. There are two initial roots, two speeds, two steps, two graphs and 48 replicates. All Q-values start at the unrounded expected payoffs of the selected root. Within each root and step, the graph and speed comparisons are paired by replicate using common action uniforms. The seed inputs are 826733, root index and step index, in the order in experiments/quartets.py.
- The x and y fields give post-update role averages of action probabilities. abs_x is the absolute difference of x from its initial equilibrium probability within that run. sd_x uses the population standard deviation over all 44 investor probabilities. sd_quartet uses the population standard deviation over 11 means of the four investors sharing a within-class index, including on the varied graph where these four are only labels. W1_I and W1_T use Euclidean distance to the starting point mass in the corresponding role.
- summary.csv gives sample means and standard errors over 48 independent runs or within-run differences. The latter are identified by fixed-varied for the partner change and 1-0.7 for the speed change. Divide the sample standard deviation of the differences by sqrt(48). Never pool times on one path as replicates.
- spectra.csv compares the full 176-dimensional linearization with centered finite differences of the exact graph drift using step 1e-6. J_diff is the largest entrywise difference. homogeneous gives the largest real part of the 4-dimensional block. investor_mode is the largest centered investment rate with abstention components set to zero. full and numerical give the largest real parts of the analytic and finite-difference Jacobians. positive counts real parts above 1e-8 in this separated example. run.json and analysis.json record checksums.

### Mixed starts

- This targeted design followed observation of between-quartet dispersion. No additional runs were selected by outcome. outputs/polarized/branches.csv gives roots with two through seven high-investment quartets. The low and high branch intervals are [0,0.05] and [0.96,1]. run.json includes outward-rounded interval endpoints for the four map bounds and the bound on beta, along with numerical refinement checks, settings and hashes. Only the fixed graph is predicted to have these particular equilibria.
- Set the first five quartets high and the other six low. Copy exactly the same initial array to both graphs, with speed ratio 0.7. This deliberately arranged start falls outside the independent common-law hypothesis of the transport approximation theorem. Use a fresh seed of 826734 and the step index. There are 192 additional paths with 48 replicates for each graph and step. Pair only the two graphs at the same step. The two Q-error fields in paths.csv take the square root of the average over all vertices of the squared Euclidean distances to the indicated deterministic paths at the same time. summary.csv averages those run-level statistics.
- reference.csv uses the stationary initial array for the fixed-graph ODE. It solves the varied-graph ODE with conditional rewards computed by Bernoulli convolution. The transport path uses the same initial empirical laws with uniform role weights. Both integrations use fourth-order Runge--Kutta with step 0.01. Refinement is checked against 0.02 at all nine recorded times.
- Figure 6 uses step 0.0005. Panel a takes both graphs at the high root and ratio 0.7. Panel b takes the varied graph at the high root and both ratios. Panel c takes the two mixed starts with graph-specific ODE lines. Symbols use the relevant summary.csv and error bars give one standard error. The optional --audit flag requires audit_panel_alignment on PYTHONPATH. Copy outputs/quartets/quartets.pdf to the manuscript figures directory after regeneration.

## What the pairwise projection retains

With the other archived outputs present, run the following commands from the repository root.

~~~bash
python3 -B -m experiments.projection
python3 -B -m experiments.audit
~~~

The first command enumerates all 64 joint actions for each six-vertex design, with w in {1,3,6} and step size in {0.01,0.001,0.0001}. The w = 6 illustration was selected after exploring initial slopes. In outputs/projection/enumeration.json, even and odd refer to the two parity designs. Conditional rewards are exact fractions in vertex order A0, A1, B0, B1, T0, T1, with the positive action first. The derivative array holds the initial graph ODE slopes of the two role means. The finite_step array holds expected policy changes after one discrete update divided by step size. Only the rewards are computed using rational arithmetic. There is no sampling uncertainty. The test with eight vertices checks that changing the partition of trustees while preserving the investor-set counts leaves the full reward array unchanged for all 256 actions.

The read-only audit uses the Python standard library. It checks the recorded file hashes and counts trajectories by design rather than counting checkpoints. It reconstructs the numerical rows in Tables II to VI. To compare the formatted values against the manuscript, supply its LaTeX file as the sole argument. Table IV uses the archived root intervals and the largest real parts among the four eigenvalues at each speed. Table VI compares the signs from the graph-level spectra. Tables II, III and V use replicate-level files directly. This procedure does not attempt to validate mathematical proofs.

## Random partitions and sensitivity checks

~~~bash
OPENBLAS_NUM_THREADS=1 python3 -B -m experiments.ensemble
python3 -B -m experiments.threshold_grid
~~~

The first command takes the high root from outputs/equilibria/certificate.json. It tests local stability in the deterministic graph equation. No sampled action path enters this comparison. Run experiments.certify first if building from an empty output tree.

- outputs/ensemble/layers.csv records all vertex labels in each random partition. Vertices start at zero. Take blocks 1 through k for the balanced design and 1 through k/2 for the unequal design to reconstruct an investor degree k. The graph remains static for the analysis. Any block containing duplicate edges is redrawn. Replicate indices 0 through 99 identify independent sequences, with a separate seed per design. The degree settings of a sequence reuse earlier blocks.
- The first design uses 44 investors, 44 trustees and a learning speed ratio of 0.7. Seed 1947631 generates 100 sequences of random partitions, each inspected at seven degrees. These spectra motivated the sharper feedback criterion. The second design uses 48 investors, 32 trustees and ratio 0.84. Seed 7340610 generates 100 new sequences, each inspected at three degrees. These 300 graph instances were checked after the criterion was derived.
- spectra.csv records the largest overlap, minimum centered eigenvalues of the co-investor matrix and the augmented matrix K, the spectral abscissa of the full Jacobian and the absolute imaginary part of a leading eigenvalue. The signs determining stability are positive for each definiteness test and negative for the full Jacobian. summary.csv counts the three outcomes for each degree. Table VI reproduces the counts. ensemble.json records the seeds and hashes.
- outputs/composition/threshold_grid.csv varies relative productivity and both inverse temperatures with four agents per role per group. It compares derivatives at w = 1 to central differences of equilibria computed from direct binomial sums at 1 plus or minus 0.0001. The derivative columns are in probability units. Multiplying by 100 gives percentage points per unit w. These are deterministic calculations. The 45 sensitivity settings and 1,000 graph instances are separate from the 5,952 discrete trajectories.

## Complete rebuild

For an independent run, work in a copy with an empty outputs directory. Use Python 3.14.4 with NumPy 2.3.5 for the numerical steps. Matplotlib 3.11.2 was used separately for plotting. The workers use NumPy random generators and the operating system's spawn method. Runtime and byte-level reproducibility can vary across CPU architectures, library versions and floating-point implementations. Compare numerical values at appropriate precision across environments. Every statistical contrast uses only the pairing described in its section.

~~~bash
export OPENBLAS_NUM_THREADS=1
python3 -B -m experiments.certify
python3 -B -m unittest discover -s test -v
python3 -B -m experiments.overlap
python3 -B -m experiments.overlap_summary
python3 -B -m experiments.validation
python3 -B -m experiments.validation_summary
python3 -B -m experiments.stability
python3 -B -m experiments.sensitivity
python3 -B -m experiments.composition
python3 -B -m experiments.composition_summary
python3 -B -m experiments.composition_checks
python3 -B -m experiments.quartets
python3 -B -m experiments.quartets_summary
python3 -B -m experiments.polarized
python3 -B -m experiments.projection
python3 -B -m experiments.ensemble
python3 -B -m experiments.threshold_grid
python3 -B -m experiments.audit
python3 -B -m experiments.plot_initial
python3 -B -m experiments.plot_stability
python3 -B -m experiments.plot_composition
python3 -B -m experiments.plot_quartets
~~~
