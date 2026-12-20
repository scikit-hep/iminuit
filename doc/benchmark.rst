.. include:: bibliography.txt

Benchmarks
==========

A fit can take a long time because each call to the cost function is
expensive, or because the minimizer makes many calls. Time the cost
function on its own and check :attr:`iminuit.Minuit.nfcn` after the fit.

Speed of an unbinned fit
------------------------

We fit a signal fraction, a Gaussian mean and width, and an exponential
background scale. The model uses `numba_stats`_ and the data come from a
fixed random seed. Each timing includes resetting the fit and running
:meth:`iminuit.Minuit.migrad`. Compilation and data generation are excluded.

The table shows median times in **milliseconds per fit** on an Apple
M5 Pro. The parallel implementation uses six threads and fast math.

.. csv-table::
   :header: "Events", "UnbinnedNLL", "Numba", "Numba cfunc", "Parallel Numba"

   "10", 0.295, 0.117, 0.083, 17.0
   "1,000", 0.722, 0.663, 0.596, 9.16
   "100,000", 90.2, 140, 90.6, 39.4
   "1,000,000", 967, 1015, 995, 234

* Start with :class:`iminuit.cost.UnbinnedNLL`. On this model it is close
  to a compiled cost with a C callback for large samples.
* For many small fits, the call overhead can matter. At ten events a
  `numba`_ ``cfunc`` saved about 0.2 ms per fit here.
* For large samples, try parallelizing the cost. The overhead outweighed
  the gain at 1,000 events. Measure with different values of
  ``NUMBA_NUM_THREADS`` and check the fitted values and uncertainties.
  Fast math permits changes to floating-point arithmetic.
* If you can integrate the model over bins, consider a
  :doc:`binned fit <notebooks/binned_vs_unbinned>`. Its cost depends
  primarily on the number of bins.

The choice of density implementation also matters. Evaluating the same
negative log-likelihood once on this machine took 25 µs with
``scipy.stats`` and 1.1 µs with ``numba_stats`` at ten events. At a
million events it took 16 ms and 11 ms, respectively. See the
:doc:`Numba examples <notebooks/numba>`.

These measurements use iminuit `e030ff1
<https://github.com/scikit-hep/iminuit/commit/e030ff15a06f50a7f15a3da3422aaa91869c427e>`_
with Minuit2 6.42.00, Python 3.14.10, NumPy 2.5.5, Numba 0.68.1,
numba-stats 1.14.0 and SciPy 1.18.1. The
`measurements on macOS and Linux
<https://github.com/cdeil/minuit-checks/blob/fcfd855bbbfd6359c181068172fd9bbe503aa7d6/benchmarks.md>`_
include the spread and a comparison before and after removing the sort
from ``UnbinnedNLL``. On the Mac the million-event fit went from 5.78 s
to 0.97 s. The ten-event fit went from 0.21 ms to 0.30 ms.

How does iminuit compare with RooFit?
-------------------------------------

On the same unbinned fit, `RooFit`_ was faster than :class:`iminuit.cost.UnbinnedNLL`
on one thread. A custom Numba cost using six threads was fastest on the
two larger samples. At 1,000 events the overhead of parallel execution
outweighed the gain. We did not test parallel RooFit.

.. csv-table:: Median milliseconds per fit on an Apple M5 Pro
   :header: "Events", "RooFit CPU", "iminuit + UnbinnedNLL", "iminuit + Numba (6 threads)"

   "1,000", 0.698, 1.05, 16.1
   "100,000", 77.6, 139, 46.4
   "1,000,000", 877, "1,614", 326

Both packages use Minuit2. We gave them the same events, starting values,
step sizes and limits. Both densities are normalized on [0, 1]. The fit
varies the Gaussian mean and width, exponential slope and signal fraction.
The single-thread iminuit fit uses a Numba-compiled density. The parallel
cost computes the negative log-likelihood directly with fast math.

Unlike the first table, this comparison includes an explicit HESSE step
after MIGRAD. The times cover minimizer setup and fitting, excluding data
conversion and compilation. We ran seven fits after warm-up with ROOT
6.42.02 for RooFit and Minuit2 6.42.00 for iminuit. Fitted values agreed
within a millionth of a standard error and uncertainties within 0.001%.

See the `script, timing spread and Linux results
<https://github.com/cdeil/minuit-checks/blob/3689a77cbd188cb344bbd566bf8c20c84582143e/benchmarks.md#roofit-and-iminuit>`_.

Minuit2 vs other optimisers
---------------------------

How many calls does each algorithm need, and how close does it get to
the known minimum? We start at zero and minimize a separable function
without supplying derivatives.

.. code-block:: python

    def cost(x):
        z = y - x
        return np.sum(z**2 + 0.1 * z**4)

Each component of ``y`` is drawn from a normal distribution with mean
zero and standard deviation five. The minimum is at ``x = y``.
Each cell gives **calls per parameter / largest absolute parameter error**.
The two numbers are separate medians over the same 16 targets for every
method, including runs that reached their evaluation limit.

.. csv-table::
   :header: "Method", "2 parameters", "10 parameters", "100 parameters"

   MIGRAD 0, 16.8 / 0.00089, 29.8 / 0.013, 57.2 / 0.015
   MIGRAD 1 (default), 21.8 / 0.00089, 41.0 / 2.4e-06, 113.4 / 1.4e-06
   MIGRAD 2, 27.2 / 0.00089, 55.3 / 2.4e-06, 221.5 / 1.4e-06
   NLopt BOBYQA, 16.8 / 0.0011, 34.5 / 0.04, 25.0 / 0.032
   NLopt NEWUOA, 12.8 / 9.4e-05, 32.4 / 0.0085, 56.1 / 0.031
   NLopt PRAXIS, 23.8 / 1.6e-15, 50.0 / 1.6e-06, 219.2 / 0.025
   NLopt SBPLX, 32.2 / 0.0013, 43.5 / 0.0013, 50.7 / 0.00072
   SciPy BFGS, 16.5 / 7e-07, 36.8 / 1.5e-06, 100.0 / 2.1e-06
   SciPy CG, 17.2 / 4.6e-08, 12.1 / 6e-07, 14.1 / 1.5e-07
   SciPy L-BFGS-B, 14.2 / 7.4e-07, 15.4 / 2.9e-07, 16.2 / 8e-07
   SciPy Powell, 42.5 / 3.4e-12, 39.8 / 5.7e-12, 48.8 / 7e-12
   SciPy Nelder-Mead, 69.0 / 2.6e-05, 200.0 / 3, 200.0 / 10

MIGRAD uses the indicated :attr:`iminuit.Minuit.strategy`.
`scipy.optimize`_ uses each solver's defaults. For `NLopt`_ 2.11.0
we set the absolute parameter tolerance to ``0.01``. Nelder-Mead
reported success in 2 of 16 runs at ten parameters and none at 100.
All other configurations reported success in all 16 runs.

At 100 parameters strategy 0 used about half as many calls as strategy 1,
with a larger error. SciPy's CG needed very few calls on this problem.
The coordinates are independent and stopping criteria differ. The table
does not measure wall time, the quality of uncertainty estimates or
performance on correlated fits.

Reproduce the measurements
--------------------------

From an iminuit checkout with submodules initialized, run the following
in a fresh environment. The first benchmark selection times a small
subset of the `cost benchmarks
<https://github.com/scikit-hep/iminuit/blob/develop/bench/test_cost.py>`_.

.. code-block:: bash

    uv venv --python 3.14
    uv pip install . numba-stats scipy pytest-benchmark nlopt
    NUMBA_NUM_THREADS=6 .venv/bin/python -m pytest bench/test_cost.py \
        -k 'test_minuit_UnbinnedNLL and False' \
        --benchmark-warmup=on --benchmark-min-rounds=7
    .venv/bin/python doc/plots/bench.py

The :download:`optimizer comparison script <plots/bench.py>` prints
the medians and the number of successful fits for each configuration.
