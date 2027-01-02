.. include:: bibliography.txt

.. _faq:

.. currentmodule:: iminuit

FAQ
===

Disclaimer: Read the excellent MINUIT user guide!
-------------------------------------------------

Many technical questions are nicely covered by the `Minuit reference manual <https://cds.cern.ch/record/2296388>`_ of the original MINUIT in Fortran, on which MINUIT2 is based. Still relevant is chapter 5, which covers all the questions that one encounters when using Minuit in practice. If you have trouble with the fit, there is advice in sections 5.6 and 5.7 on how to fix common issues.

Another source is the :download:`MINUIT User's guide <mnusersguide.pdf>`, which covers the C++ Minuit2 library on which iminuit is based. It also contains advice on troubleshooting, we will frequently refer to it here. However, the Fortran manual usually goes into more detail and is therefore preferred.

I don't understand :meth:`Minuit.hesse`, :meth:`Minuit.minos`, :attr:`Minuit.errordef`; what do these do?
-----------------------------------------------------------------------------------------------------------
How do I interpret the parameter errors?
----------------------------------------
How do I obtain a high-quality error matrix?
--------------------------------------------
What effect has setting limits on the parameter uncertainties?
--------------------------------------------------------------

The MINUIT2 user's guide explains all about it, see pages 6-8 and 38-40.

Near a parameter limit, an accurate covariance matrix can still give a
symmetric HESSE interval that extends outside the allowed range. For example,
consider a least-squares fit to one observation, 0.2, with unit uncertainty
and a non-negative parameter.

.. code-block:: python

    from iminuit import Minuit


    def chi2(x):
        return (x - 0.2) ** 2


    m = Minuit(chi2, x=0.5)
    m.errordef = Minuit.LEAST_SQUARES
    m.limits["x"] = (0, None)
    m.migrad().hesse()
    print(m.valid, m.fmin.has_accurate_covar)  # True True
    print(f"{m.values['x'] - m.errors['x']:.2f}")  # -0.69

    m.minos("x")
    err = m.merrors["x"]
    print(err.lower_valid, err.at_lower_limit)  # True True

The lower MINOS scan ends at zero, where the cost has risen by only about
0.04. The upper scan reaches the target rise of 1 near 1.2. Check the limit
flags alongside the scan validity flags when interpreting the result. A scan
can report success after reaching a parameter limit before the target rise.

I want to cite iminuit in my paper. Help?
------------------------------------------------

We use Zenodo to make each iminuit release citable. You can either cite iminuit as a software or you can cite the exact version that was used for your analysis. For more details, see `Zenodo`_.

Can I have parameter limits that depend on each other (e.g. x^2 + y^2 < 3)?
---------------------------------------------------------------------------

MINUIT was only designed to handle box constraints, meaning that the limits on the parameters are independent of each other and constant during the minimization. If you want limits that depend on each other, you have three options (all with caveats), which are listed in increasing order of difficulty:

1) Change the variables so that the limits become independent. For example, transform from Cartesian coordinates to polar coordinates for a circle. This is not always possible, of course.

2) Use another minimizer to locate the minimum which supports complex boundaries. The `nlopt`_ library and `scipy.optimize`_ have such minimizers. Once the minimum is found and if it is not near the boundary, place box constraints around the minimum and run iminuit to get the uncertainties (make sure that the box constraints are not too tight around the minimum). Neither `nlopt`_ nor `scipy`_ can give you the uncertainties. :meth:`Minuit.scipy` runs the SciPy minimizers from iminuit and accepts their constraints, see the :doc:`tutorial on SciPy minimizers and constraints <notebooks/scipy_and_constraints>`.

3) Artificially increase the negative log-likelihood in the forbidden region. This is not as easy as it sounds.

The third method done properly is known as the `interior point or barrier method <https://en.wikipedia.org/wiki/Interior-point_method>`_. A glance at the Wikipedia article shows that one has to either run a series of minimizations with iminuit (and find a clever way of knowing when to stop) or implement this properly at the level of a Newton step, which would require changes to the complex and convoluted internals of MINUIT2.

Warning: you cannot just add a large value to the likelihood when the parameter boundary is violated. MIGRAD expects the likelihood function to be differentiable everywhere, because it uses the gradient of the likelihood to go downhill. The derivative at a discrete step is infinity and zero in the forbidden region. MIGRAD does not like this at all.

What happens when I change the strategy?
----------------------------------------

See page 5 of the MINUIT2 user guide for a rough explanation what this does. Here is our detailed explanation, extracted from looking into the source code and doing benchmarks.

* ``strategy = 0`` is the fastest and the number of function calls required to minimize scales linearly with the number of fitted parameters. The Hesse matrix is not computed during the minimization (only an approximation that is continuously updated). When the number of fitted parameters > 10, you should prefer this strategy.
* ``strategy = 1`` (default) is medium in speed. The number of function calls required scales quadratically with the number of fitted parameters. The different scales come from the fact that the Hesse matrix is explicitly computed after the minimization has converged, if the approximation was still changing. The minimization continues if the updated estimate of the distance to the minimum is too large.
* ``strategy = 2`` has the same quadratic scaling as strategy 1 but is even slower. The Hesse matrix is always explicitly computed at the start and after the minimization has converged.

If you have a function that is everywhere analytical and the Hesse matrix varies not too much, strategy 0 should give you good results. Strategy 1 and 2 are better when these conditions are not given. The approximated Hesse matrix can become distorted in this case. The explicit computation of the Hesse matrix may help Minuit to recover after passing through such a region.

How do I get Hesse errors for sigma=2, 3, ...?
----------------------------------------------

For a least-squares function, you use ``errordef = sigma ** 2`` and for a negative log-likelihood function you use ``errordef = 0.5 * sigma ** 2``.

Why do extra messages appear in the terminal when I use `print_level=2` or larger?
------------------------------------------------------------------------------------

A `print_level=2` or higher activates internal debug messages directly from C++ MINUIT, which we cannot capture and print nicely in a Jupyter notebook, sorry.

Is it possible to stop iminuit by setting a tolerance for changes in the minimized function or the parameters?
--------------------------------------------------------------------------------------------------------------------------

No. MINUIT only uses the *Estimated-Distance-to-Minimum* (EDM) stopping criterion. It stops, if the difference between the actual function value at the estimated minimum location and the estimated function value at that location, based on MINUIT's internal parabolic approximation of the function, is small. This criterion depends strongly on the numerically computed first and second derivatives. Therefore, problems with MINUIT's convergence are often related to numerical issues when the first and second derivatives are computed.

More information about the EDM criterion can be found in the `MINUIT paper`_.

.. _faq-no-uncertainties:

How do I fit data without known uncertainties?
----------------------------------------------

Do not just pass 1 as the uncertainty. iminuit takes the uncertainties that you pass as the standard deviations of the data. If they are not, two things go wrong.

**The parameter uncertainties are wrong.** They are proportional to the uncertainties of the data. If the data scatter by 20 around the model and you pass 1, the parameter uncertainties are 20 times too small. A reduced chi-square far from 1 shows this, see :attr:`iminuit.util.FMin.reduced_chi2`.

**MIGRAD can stop before the minimum.** It stops when it expects the cost function to be less than ``0.0002 * errordef`` above the minimum, see :attr:`Minuit.tol`. This suits a chi-square or a log-likelihood, where a change by ``errordef`` is one standard deviation. If the data values are small, a sum of squared residuals with an uncertainty of 1 can be below 0.0002 as a whole. MIGRAD then stops far from the minimum, and :attr:`Minuit.valid` is true.

Example: 30 points of an exponential decay with an amplitude of 0.003 and a noise of 0.00002. With ``LeastSquares(x, y, 1.0, model)`` MIGRAD stops after 30 calls at a cost 35 times that of the minimum. The decay time is 1.73 with an uncertainty of several hundred. The right result is 1.493 ± 0.008. With the same data in other units, an amplitude of 3000 and a noise of 20, the decay time is right, but its uncertainty is 0.0005, which is 17 times too small.

If you have a rough idea of the uncertainty, pass that. Otherwise estimate it from the scatter of the data around the fitted model, and fit again.

.. code-block:: python

    cost = LeastSquares(x, y, 1.0, model)
    m = Minuit(cost, a=1e-3, tau=1)
    m.migrad()
    for _ in range(2):
        cost.yerror = cost.yerror * np.sqrt(m.fmin.reduced_chi2)
        m.migrad()
    m.hesse()

The first fit gives a rough estimate, the second one is at the minimum, and the third one uses the final estimate. After this the reduced chi-square is 1 by construction, so you cannot test the goodness of fit any more. The parameter uncertainties are right if the model describes the data and all points have the same uncertainty. If you know how the uncertainties of the points relate to each other, pass these relative values in place of 1.

Other packages do this scaling for you. `scipy.optimize.curve_fit <https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.curve_fit.html>`_ multiplies the covariance matrix by the reduced chi-square unless you pass ``absolute_sigma=True``, and `lmfit <https://lmfit.github.io/lmfit-py/fitting.html#uncertainties-in-variable-parameters-and-their-correlations>`_ does so unless you pass ``scale_covar=False``. The recipe above gives nearly the same uncertainties. A small difference can remain, because these packages compute the covariance matrix from the first derivatives of the model only, and HESSE uses all second derivatives of the cost function. iminuit never scales on its own, because with known uncertainties the scaling hides a model that does not describe the data.

A smaller :attr:`Minuit.tol` also brings MIGRAD closer to the minimum, but the parameter uncertainties still need the scaling.

I am not sure if minimization or error estimation is reliable. What can I do?
-----------------------------------------------------------------------------

Plot the likelihood profile around the minimum as explained in the basic tutorial. Check that the parameter estimate is at the bottom. If the minimum is not parabolic, you may want to use MINOS to estimate the uncertainty interval instead of HESSE.

A fit with :attr:`Minuit.valid` true and :attr:`Minuit.accurate` false deserves a second look. MIGRAD decides when to stop from its approximation of the covariance matrix. If that approximation is poor, it can stop before the minimum. In a test with 50 fits of NIST regression problems, all 12 fits that were valid but not accurate ended more than 1 % above the minimum, and calling :meth:`Minuit.hesse` and :meth:`Minuit.migrad` again did not repair any of them. Treat such a fit as not converged. Try other start values, and check the scale of the cost function as described above.

If the fit has many parameters, call :meth:`Minuit.hesse` after :meth:`Minuit.migrad`, even if :attr:`Minuit.accurate` is true. MIGRAD approximates the covariance matrix from the steps that it took. With 30 or more parameters it can stop before it has explored all directions, and the errors can then be wrong by tens of percent.

If parameters are strongly correlated, HESSE can fail to notice that its result is wrong, because the differences of the cost function are dominated by rounding errors. You can check this with two more function calls. Move all parameters by one standard deviation along the direction that is measured worst. The cost function should rise by ``errordef``.

.. code-block:: python

    import numpy as np


    def relative_rise(m):
        free = ~np.array(m.fixed)
        cov = np.array(m.covariance)[np.ix_(free, free)]
        sigma = np.sqrt(np.diag(cov))
        eigenvalues, vectors = np.linalg.eigh(cov / np.outer(sigma, sigma))
        x = np.array(m.values)
        step = np.zeros_like(x)
        step[free] = sigma * vectors[:, -1] * np.sqrt(eigenvalues[-1])
        return (np.mean([m.fcn(x - step), m.fcn(x + step)]) - m.fval) / m.errordef

The result is close to 1 if the cost function is parabolic in this range. If it is much smaller than 1, the errors are too small, and the fit may have stopped far from the minimum. Remove the correlation by a change of variables, for example, fit one of the parameters and the differences of the others to it. If it is much larger than 1, the errors are too large or the cost function is not parabolic, and you should look at the profile. The check does not work if the step leaves the parameter limits, and it does not find a better minimum elsewhere.

How can I use my own integration rule for a binned fit?
--------------------------------------------------------

For a one-dimensional :class:`iminuit.cost.ExtendedBinnedNLL` fit, integrate
the scaled density in each bin and return the cumulative expected counts at
the bin edges as the ``scaled_cdf``. Start the cumulative sum at zero at
the first edge. The cost function takes successive differences to recover
the expected counts in the bins.

This example uses Simpson's rule on a scaled exponential density.

.. code-block:: python

    import numpy as np
    from iminuit import Minuit
    from iminuit.cost import ExtendedBinnedNLL

    def scaled_density(x, yield_):
        return yield_ * np.exp(-x)

    def scaled_cdf(edges, yield_):
        left, right = edges[:-1], edges[1:]
        middle = (left + right) / 2
        expected = (right - left) / 6 * (
            scaled_density(left, yield_)
            + 4 * scaled_density(middle, yield_)
            + scaled_density(right, yield_)
        )
        return np.concatenate(([0.0], np.cumsum(expected)))

    edges = np.array([0.0, 0.3, 0.7, 1.2])
    cost = ExtendedBinnedNLL([26, 24, 20], edges, scaled_cdf)
    m = Minuit(cost, yield_=80)
    m.limits["yield_"] = (0, None)
    m.migrad()

Here ``yield_`` is the expected count on the full support, from zero to
infinity. The sum of the expected bin counts covers only the histogram range.
Check your integration rule against a known integral or a more accurate
calculation if the density changes rapidly within a bin.

Why do you shout at me with CAPITAL LETTERS so much?
----------------------------------------------------

Sorry, that's just how it was in the old FORTRAN days from which MINUIT originates. Computers were incredibly loud back then and everyone was shouting all the time!

Seriously though: People were using typewriters. There was only a single font and no way to make letters italic or even bold, to set apart normal text from code. So people used CAPITAL LETTERS a lot for code in technical writing. For these historic reasons, MINUIT, MIGRAD, and HESSE are often written with capital letters here.
