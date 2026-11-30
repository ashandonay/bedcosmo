import torch
import pyro
import pyro.poutine as poutine
import pyro.distributions as dist
from pyro.contrib.util import lexpand
from pyro.infer.autoguide.utils import mean_field_entropy
import math
from torch.utils.data import Dataset
from bedcosmo.profiling import profile_method
from bedcosmo.custom_dist import PresampledPrior
from bedcosmo.prior_flow import PriorFlow


def transform_input_standard_normal_log_prob(experiment, samples: torch.Tensor) -> torch.Tensor:
    """``log N(0, I)(y)`` with ``y = params_to_unconstrained(theta)``.

    Used when ``transform_input=True`` and the bijector Gaussianizes the prior
    (joint Gaussianizer or empirical build-prior gaussianizer), so evaluation
    pairs ``log N(0, I)(y)`` with the flow density ``log q(y)`` at the same ``y``.
    """
    batch_shape = samples.shape[:-1]
    flat = samples.reshape(-1, samples.shape[-1])
    with torch.no_grad():
        y = experiment.params_to_unconstrained(flat)
        log_prob = -0.5 * (y.pow(2).sum(dim=-1) + y.shape[-1] * math.log(2.0 * math.pi))
    return log_prob.reshape(batch_shape)


def nmc_eig(
    model,
    design,
    observation_labels,
    target_labels=None,
    N=100,
    M=10,
    M_prime=None,
    independent_priors=False,
    contrastive=False,
):
    """
    Based on Pyro implementation from:

    https://github.com/pyro-ppl/pyro/blob/dev/pyro/contrib/oed/eig.py

    adding an option for contrastive sampling to convert to a lower bound

    """

    if isinstance(observation_labels, str):  # list of strings instead of strings
        observation_labels = [observation_labels]
    if isinstance(target_labels, str):
        target_labels = [target_labels]

    # Take N samples of the model
    expanded_design = lexpand(design, N)  # N copies of the model
    trace = poutine.trace(model).get_trace(expanded_design)  # sample y_n and theta_n N times
    trace.compute_log_prob()  # compute likelihood p(y_n | theta_n,0, d)

    if M_prime is not None:
        y_dict = {l: lexpand(trace.nodes[l]["value"], M_prime) for l in observation_labels}
        theta_dict = {l: lexpand(trace.nodes[l]["value"], M_prime) for l in target_labels}
        theta_dict.update(y_dict)
        # Resample M values of u and compute conditional probabilities
        # WARNING: currently the use of condition does not actually sample
        # the conditional distribution!
        # We need to use some importance weighting
        conditional_model = pyro.condition(model, data=theta_dict)
        if independent_priors:
            reexpanded_design = lexpand(design, M_prime, 1)
        else:
            # Not acceptable to use (M_prime, 1) here - other variables may occur after
            # theta, so need to be sampled conditional upon it
            reexpanded_design = lexpand(design, M_prime, N)
        retrace = poutine.trace(conditional_model).get_trace(reexpanded_design)
        retrace.compute_log_prob()
        conditional_lp = sum(retrace.nodes[l]["log_prob"] for l in observation_labels).logsumexp(
            0
        ) - math.log(M_prime)
    else:
        # This assumes that y are independent conditional on theta
        # Furthermore assume that there are no other variables besides theta

        # sum together likelihood terms for p(y_n|theta_n,0, d)
        conditional_lp = sum(
            trace.nodes[l]["log_prob"] for l in observation_labels
        )  # shape (N, num_designs)

    # calculate y_n from the model:
    y_dict = {l: lexpand(trace.nodes[l]["value"], M) for l in observation_labels}
    # Resample M values of theta and compute conditional probabilities
    conditional_model = pyro.condition(model, data=y_dict)
    # Using (M, 1) instead of (M, N) - acceptable to re-use thetas between ys because
    # theta comes before y in graphical model
    reexpanded_design = lexpand(design, M, 1)
    retrace = poutine.trace(conditional_model).get_trace(
        reexpanded_design
    )  # sample theta_n,m M times conditioned on y_n
    retrace.compute_log_prob()  # compute likelihood p(y_n|theta_n,m, d)
    if not contrastive:
        # sum together likelihood terms for p(y_n|theta_n,m, d) with extra term from 1/M
        # returns log summed exponentials log(exp(x_1)+exp(x_2)..) of each row of the input tensor in the given dim (0)
        marginal_lp = sum(retrace.nodes[l]["log_prob"] for l in observation_labels).logsumexp(
            0
        ) - math.log(M)

        # terms = conditional_lp - marginal_lp
        # nonnan = (~torch.isnan(terms)).sum(0).type_as(terms)
        # terms[torch.isnan(terms)] = 0.0
        # return terms.sum(0) / nonnan
        return _safe_mean_terms(conditional_lp - marginal_lp)[1]
    else:
        marginal_log_probs = torch.cat(
            [
                lexpand(conditional_lp, 1),
                sum(retrace.nodes[l]["log_prob"] for l in observation_labels),
            ]
        )  # shape (M+1, N, num_designs)
        marginal_lp_lower = marginal_log_probs.logsumexp(0) - math.log(M + 1)
        marginal_lp_upper = marginal_log_probs[1:].logsumexp(0) - math.log(M)
        return (
            _safe_mean_terms(conditional_lp - marginal_lp_lower)[1],
            _safe_mean_terms(conditional_lp - marginal_lp_upper)[1],
        )


def vnmc_eig(
    model,
    design,
    observation_labels,
    target_labels,
    num_samples,
    num_steps,
    guide,
    optim,
    return_history=False,
    final_design=None,
    final_num_samples=None,
    contrastive=False,
):
    if isinstance(observation_labels, str):
        observation_labels = [observation_labels]
    if isinstance(target_labels, str):
        target_labels = [target_labels]

    loss = _vnmc_eig_loss(model, guide, observation_labels, target_labels, contrastive)
    return opt_eig_ape_loss(
        design,
        loss,
        num_samples,
        num_steps,
        optim,
        return_history,
        contrastive,
        final_design,
        final_num_samples,
    )


def _vnmc_eig_loss(model, guide, observation_labels, target_labels, contrastive=False):
    """VNMC loss: to evaluate directly use `vnmc_eig` setting `num_steps=0`."""

    def loss_fn(design, num_particles, evaluation=False, **kwargs):
        N, M = num_particles
        expanded_design = lexpand(design, N)  # N copies of the model

        # Sample from p(y, theta | d)
        trace = poutine.trace(model).get_trace(expanded_design)
        # sample y_n and theta_n N times
        # POSSIBLE BUG: only one theta is sampled ? FIXED
        y_dict = {l: lexpand(trace.nodes[l]["value"], M) for l in observation_labels}

        # Sample M times from q(theta | y, d) for each y
        reexpanded_design = lexpand(expanded_design, M)
        conditional_guide = pyro.condition(guide, data=y_dict)  # condition the guide on y_n
        # sample theta_n,m M times for each y_n
        guide_trace = poutine.trace(conditional_guide).get_trace(
            y_dict, reexpanded_design, observation_labels, target_labels
        )
        theta_y_dict = {l: guide_trace.nodes[l]["value"] for l in target_labels}
        theta_y_dict.update(y_dict)  # theta_y_dict contains theta_n,m and y_n
        # theta_n,m has shape [M,N,n_designs]
        guide_trace.compute_log_prob()  # compute q(theta_n,m | y_n, d, phi), site-wise log probabilities of each trace. (shape = batch_shape)

        if contrastive:
            # concatenate original sample theta_0 to be included in the inner sum
            theta_y_dict = {
                l: torch.cat([lexpand(trace.nodes[l]["value"], 1), theta_y_dict[l]], dim=0)
                for l in target_labels
            }
            y_dict = {
                l: torch.cat([lexpand(trace.nodes[l]["value"], 1), y_dict[l]], dim=0)
                for l in observation_labels
            }
            M += 1
            reexpanded_design = lexpand(expanded_design, M)
            conditional_guide = pyro.condition(guide, data=y_dict)  # condition the guide on y_n
            guide_trace = poutine.trace(conditional_guide).get_trace(
                y_dict, reexpanded_design, observation_labels, target_labels
            )
            theta_y_dict = {l: guide_trace.nodes[l]["value"] for l in target_labels}
            theta_y_dict.update(y_dict)
            guide_trace.compute_log_prob()

        # Re-run that through the model to compute the joint for a given theta_n and y_n
        modelp = pyro.condition(model, data=theta_y_dict)
        # sample y_n and theta_n,m M times
        model_trace = poutine.trace(modelp).get_trace(reexpanded_design)
        model_trace.compute_log_prob()  # compute joint likelihood p(y_n, theta_n,m, | d)

        terms = -sum(guide_trace.nodes[l]["log_prob"] for l in target_labels)  # q(theta_nm | y_n)
        terms += sum(model_trace.nodes[l]["log_prob"] for l in target_labels)  # p(theta_nm)
        terms += sum(
            model_trace.nodes[l]["log_prob"] for l in observation_labels
        )  # p(y_n | theta_nm, d)

        if evaluation:
            trace.compute_log_prob()  # compute likelihood p(y_n | theta_n,0, d)
            conditional_lp = sum(
                trace.nodes[l]["log_prob"] for l in observation_labels
            )  # p(y_n | theta_n, d)

        # to calculate lower and upper bounds:
        if contrastive:
            # including the original sample of theta_0 from which y was sampled to get the lower bound:
            lower_terms = -terms.logsumexp(0) + math.log(M)
            # excluding the original sample to get the upper bound:
            upper_terms = -terms[1:].logsumexp(0) + math.log(M - 1)
            if evaluation:
                lower_terms += conditional_lp
                upper_terms += conditional_lp
            lower_agg_loss, lower_loss = _safe_mean_terms(lower_terms)
            upper_agg_loss, upper_loss = _safe_mean_terms(upper_terms)
            agg_loss = (lower_agg_loss, upper_agg_loss)
            loss = (lower_loss, upper_loss)
        else:
            # returns log summed exponentials log(exp(x_1)+exp(x_2)..) of each row of the input tensor in the given dim (0)
            terms = -terms.logsumexp(0) + math.log(M)
            if evaluation:
                terms += conditional_lp
            agg_loss, loss = _safe_mean_terms(terms)

        return agg_loss, loss

    return loss_fn


def nf_loss(
    samples,
    context,
    guide,
    experiment,
    rank=0,
    verbose_shapes=False,
    chunk_size=None,
):
    """
    Computes the negative log-probability loss for a normalizing flow model given pre-sampled data.

    Scope: this is the *posterior* half of the EIG only -- it scores the guide
    and returns ``H[q(theta | y, d)]`` per design. The prior half is the
    caller's job, because it needs no guide and no flow: see
    ``entropy.plugin_entropy_from_log_probs`` and ``Evaluator._prior_entropy``.
    ``EIG = H_prior - H_post`` is then a subtraction at the call site.

    Parameters:
    - samples: Pre-sampled parameter values (theta), shape
      (num_particles, num_designs, dim), or (1, num_particles, num_designs, dim) with
      the training DataLoader's batch dim.
    - context: The design tensor (batch of designs).
    - guide: The normalizing flow guide model (e.g., a Pyro or zuko flow).
    - experiment: Object with transform_input, params_to_unconstrained, cosmo_params, etc.
    - rank: The rank of the current process.
    - verbose_shapes: Whether to print tensor shapes for debugging (default: False).
    - chunk_size: If not None, evaluate log_prob in chunks of this size along the
                  flattened batch dimension to reduce peak memory usage.

    Returns:
    - agg_loss: ``posterior_entropy`` summed over designs (the training objective).
    - posterior_entropy: Per-design ``E[-log q]`` in NATS, the mean over the particle
      dim (-2). This is the EIG's posterior term.
    - neg_log_prob: The per-sample ``-log q`` terms, shaped like ``samples[..., 0]``.

    Non-finite terms are not masked: they propagate, so training stops on them and
    an evaluation cannot silently drop particles from H_post.
    """
    # Store original batch shape
    batch_shape = samples.shape[:-1]  # e.g. [num_particles, num_designs]

    # Flatten samples and contexts for normalizing flow input
    flattened_samples = samples.view(-1, samples.shape[-1])
    flattened_context = context.view(-1, context.shape[-1])

    if verbose_shapes and rank == 0:
        print(f"Context shape: {context.shape}")
        print(f"Samples shape: {samples.shape}")
        print(f"Flattened samples shape: {flattened_samples.shape}")
        print(f"Flattened context shape: {flattened_context.shape}")
        if chunk_size is not None:
            print(f"Using chunk_size = {chunk_size}")

    # Transform to unconstrained space if needed
    if experiment.transform_input and not getattr(experiment, "internal_prior_transform", False):
        y_flat = experiment.params_to_unconstrained(flattened_samples)
    else:
        y_flat = flattened_samples

    # Focused-target guide: keep only the inferred (target) columns before the
    # flow log_prob. The generative model still sampled the full parameter
    # vector, so the omitted params are marginalized by simulation. The guard
    # fires only for a strict subset; the default (all params) path is
    # unchanged. Subsets require transform_input=False (enforced in the
    # experiment), so y_flat is the physical sample and column-slicing is exact.
    target_indices = getattr(experiment, "target_indices", None)
    if target_indices is not None and len(target_indices) != y_flat.shape[-1]:
        y_flat = y_flat[:, target_indices]

    # Compute the negative log-probability
    if chunk_size is None:
        neg_log_prob = -guide(flattened_context).log_prob(y_flat)
    else:
        # Chunk along the flattened batch dimension
        neg_log_prob_chunks = []
        for y_chunk, ctx_chunk in zip(
            y_flat.split(chunk_size, dim=0),
            flattened_context.split(chunk_size, dim=0),
        ):
            neg_log_prob_chunks.append(-guide(ctx_chunk).log_prob(y_chunk))
        neg_log_prob = torch.cat(neg_log_prob_chunks, dim=0)

    # Reshape back to original batch shape
    neg_log_prob = neg_log_prob.reshape(batch_shape)

    posterior_entropy = neg_log_prob.mean(dim=-2)
    agg_loss = posterior_entropy.sum()
    return agg_loss, posterior_entropy, neg_log_prob


def posterior_loss(
    experiment,
    guide,
    num_particles,
    nflow=False,
    verbose_shapes=False,
    evaluation=False,
    analytic_prior=True,
    context=True,
    nominal_design=False,
):
    # num_particles = num_samples
    if not nominal_design:
        expanded_design = lexpand(experiment.designs, num_particles)
    else:
        if getattr(experiment, "nominal_design", None) is None:
            raise ValueError("Nominal design not found in experiment")
        expanded_design = lexpand(experiment.nominal_design.reshape(1, -1), num_particles)
    if nflow:
        batch_shape = expanded_design.shape[:-1]
        # Sample y and theta from p(y, theta | d)
        trace = poutine.trace(experiment.pyro_model).get_trace(expanded_design)
        y_dict = {l: trace.nodes[l]["value"] for l in experiment.observation_labels}
        theta_dict = {l: trace.nodes[l]["value"] for l in experiment.cosmo_params}
        # combine y and design into the  input
        condition_input = _create_condition_input(
            design=expanded_design,
            y_dict=y_dict,
            observation_labels=experiment.observation_labels,
        )
        evaluate_samples = torch.cat(
            [theta_dict[k].unsqueeze(dim=-1) for k in experiment.cosmo_params], dim=-1
        )  # .squeeze(dim=-1)
        # Flatten batch dimensions into one batch dimension - required for nflows :(
        flattened_samples = torch.flatten(
            evaluate_samples, start_dim=0, end_dim=len(batch_shape) - 1
        )
        flattened_condition = torch.flatten(
            condition_input, start_dim=0, end_dim=len(batch_shape) - 1
        )
        # Flatten posterior dimensions - if any
        # flattened_samples = torch.flatten(flattened_samples, start_dim=0, end_dim=-1)
        if verbose_shapes:
            print("design shape", experiment.designs.shape)
            print("batch_shape", batch_shape)
            print("condition_input shape", condition_input.shape)
            print("evaluate_samples shape", evaluate_samples.shape)
            print("flattened_samples shape", flattened_samples.shape)
            print("flattened_condition shape", flattened_condition.shape)
        if context:
            # for using nflows:
            # neg_log_prob = -1*guide.log_prob(inputs=flattened_samples, context=flattened_condition)

            # for using pyro normalizing flows:
            # conditioned_guide = guide.condition(flattened_condition)
            # neg_log_prob = -1*conditioned_guide.log_prob(flattened_samples)
            # neg_log_prob = neg_log_prob.reshape(batch_shape)
            # neg_log_prob = neg_log_prob.sum(dim=-1).reshape(-1, design.shape[0])

            # for using zuko:
            neg_log_prob = -1 * guide(flattened_condition).log_prob(flattened_samples)
            neg_log_prob = neg_log_prob.reshape(batch_shape)
        else:
            neg_log_prob = -1 * guide.log_prob(inputs=flattened_samples)
            neg_log_prob = neg_log_prob.reshape(-1, experiment.designs.shape[0])
        agg_loss, loss = _safe_mean_terms(neg_log_prob)

    else:
        # Sample from p(y, theta | d) the model
        trace = poutine.trace(experiment.pyro_model).get_trace(
            expanded_design
        )  # trace: graph data structure denoting relationships amongst different pyro primitives
        y_dict = {
            l: trace.nodes[l]["value"] for l in experiment.observation_labels
        }  # trace.nodes contains a collection (OrderedDict) of site names and metadata
        theta_dict = {l: trace.nodes[l]["value"] for l in experiment.cosmo_params}

        # Run through q(theta | y, d)
        conditional_guide = pyro.condition(
            guide, data=theta_dict
        )  # set the sample statements in the guide to the values in theta_dict
        cond_trace = poutine.trace(conditional_guide).get_trace(
            y_dict, expanded_design, experiment.observation_labels, experiment.cosmo_params
        )
        cond_trace.compute_log_prob()  # compute site-wise log probabilities of each trace. (shape = batch_shape)

        terms = -sum(
            cond_trace.nodes[l]["log_prob"] for l in experiment.cosmo_params
        )  # forward pass through network and evaluate loss func
        agg_loss, loss = _safe_mean_terms(terms)

    if evaluation:
        if analytic_prior:
            # prior_entropy = model.prior_entropy() # add target labels here
            # First dimension is number of MC samples for sum - reason for zero index
            prior_entropy = sum(
                trace.nodes[l]["fn"].entropy().mean(dim=0) for l in experiment.cosmo_params
            )  # shape: [num_designs]
            loss = prior_entropy - loss
        else:
            trace.compute_log_prob()
            # First dimension is number of MC samples for sum - reason for zero index
            prior_entropy = -1 * sum(
                trace.nodes[l]["log_prob"].mean(dim=0) for l in experiment.cosmo_params
            )
            loss = prior_entropy - loss
    return agg_loss, loss


def posterior_eig(
    model,
    design,
    observation_labels,
    target_labels,
    num_samples,
    num_steps,
    guide,
    optim,
    contrastive=False,
    return_history=False,
    final_design=None,
    final_num_samples=None,
    eig=True,
    prior_entropy_kwargs={},
    *args,
    **kwargs,
):

    if isinstance(observation_labels, str):
        observation_labels = [observation_labels]
    if isinstance(target_labels, str):
        target_labels = [target_labels]  # change str to list of string

    if return_history:
        ape, history = _posterior_ape(
            model,
            design,
            observation_labels,
            target_labels,
            num_samples,
            num_steps,
            guide,
            optim,
            return_history=return_history,
            contrastive=contrastive,
            final_design=final_design,
            final_num_samples=final_num_samples,
            *args,
            **kwargs,
        )
        return (
            _eig_from_ape(model, design, target_labels, ape, eig, prior_entropy_kwargs),
            history,
        )  # calculate prior_entropy - ape (if eig=True)

    else:
        ape = _posterior_ape(
            model,
            design,
            observation_labels,
            target_labels,
            num_samples,
            num_steps,
            guide,
            optim,
            return_history=return_history,
            contrastive=contrastive,
            final_design=final_design,
            final_num_samples=final_num_samples,
            *args,
            **kwargs,
        )
        return _eig_from_ape(model, design, target_labels, ape, eig, prior_entropy_kwargs)


# APE: average posterior entropy
def _posterior_ape(
    model,
    design,
    observation_labels,
    target_labels,
    num_samples,
    num_steps,
    guide,
    optim,
    return_history=False,
    contrastive=False,
    final_design=None,
    final_num_samples=None,
    *args,
    **kwargs,
):
    loss = _posterior_loss(
        model, guide, observation_labels, target_labels, *args, **kwargs
    )  # calculate loss
    return opt_eig_ape_loss(
        design,
        loss,
        num_samples,
        num_steps,
        optim,
        return_history,
        contrastive,
        final_design,
        final_num_samples,
    )  # apply steps for optimization


def _posterior_loss(model, guide, observation_labels, target_labels, analytic_entropy=False):
    """Posterior loss: to evaluate directly use `posterior_eig` setting `num_steps=0`, `eig=False`."""

    def loss_fn(design, num_particles, evaluation=False, **kwargs):

        # num_particles = num_samples
        expanded_design = lexpand(
            design, num_particles
        )  # expand num_particles copies to left dimension

        # Sample from p(y, theta | d) the model
        trace = poutine.trace(model).get_trace(
            expanded_design
        )  # trace: graph data structure denoting relationships amongst different pyro primitives
        y_dict = {
            l: trace.nodes[l]["value"] for l in observation_labels
        }  # trace.nodes contains a collection (OrderedDict) of site names and metadata
        theta_dict = {l: trace.nodes[l]["value"] for l in target_labels}

        # Run through q(theta | y, d)
        conditional_guide = pyro.condition(
            guide, data=theta_dict
        )  # set the sample statements in the guide to the values in theta_dict
        cond_trace = poutine.trace(conditional_guide).get_trace(
            y_dict, expanded_design, observation_labels, target_labels
        )
        cond_trace.compute_log_prob()  # compute site-wise log probabilities of each trace. (shape = batch_shape)
        if evaluation and analytic_entropy:
            loss = (
                mean_field_entropy(
                    guide,
                    [y_dict, expanded_design, observation_labels, target_labels],
                    whitelist=target_labels,
                ).sum(0)
                / num_particles
            )
            agg_loss = loss.sum()
        else:
            terms = -sum(
                cond_trace.nodes[l]["log_prob"] for l in target_labels
            )  # forward pass through network and evaluate loss func
            agg_loss, loss = _safe_mean_terms(terms)

        return agg_loss, loss

    return loss_fn


def opt_eig_ape_loss(
    design,
    loss_fn,
    num_samples,
    num_steps,
    optim,
    return_history=False,
    contrastive=False,
    final_design=None,
    final_num_samples=None,
):

    if final_design is None:
        final_design = design
    if final_num_samples is None:
        final_num_samples = num_samples

    if contrastive:
        params = None
        history_upper = []
        history_lower = []
        for step in range(num_steps):
            if params is not None:
                pyro.infer.util.zero_grads(params)
            with poutine.trace(param_only=True) as param_capture:
                agg_loss, loss = loss_fn(design, num_samples, evaluation=return_history)
            params = set(
                site["value"].unconstrained() for site in param_capture.trace.nodes.values()
            )
            if torch.isnan(agg_loss[0]) or torch.isnan(agg_loss[1]):
                raise ArithmeticError("Encountered NaN loss in opt_eig_ape_loss")
            agg_loss[0].backward(retain_graph=True)
            agg_loss[1].backward(retain_graph=True)
            if return_history:
                history_lower.append(loss[0])
                history_upper.append(loss[1])
            optim(params)
            try:
                optim.step()
            except AttributeError:
                pass

        _, loss = loss_fn(final_design, final_num_samples, evaluation=True, contrastive=True)
        if return_history:
            history = torch.stack(history_lower), torch.stack(history_upper)
            return loss, history
        else:
            return loss

    else:
        params = None
        history = []
        loss_min = None
        for step in range(num_steps):
            # zero the gradients of the parameters:
            if params is not None:
                pyro.infer.util.zero_grads(params)
            # identify the parameters that are being optimized with the loss function:
            with poutine.trace(param_only=True) as param_capture:
                agg_loss, loss = loss_fn(design, num_samples, evaluation=return_history)
            # define a set including the parameter values:
            params = set(
                site["value"].unconstrained() for site in param_capture.trace.nodes.values()
            )
            if torch.isnan(
                torch.tensor(
                    [
                        torch.isnan(site["value"]).any()
                        for site in param_capture.trace.nodes.values()
                    ]
                )
            ).any():
                print("Encountered NaN in params before optim")
            if torch.isnan(agg_loss):
                raise ArithmeticError("Encountered NaN loss in opt_eig_ape_loss")
            agg_loss.backward(retain_graph=True)
            if return_history:
                history.append(loss)
            optim(params)
            # for i in list(params):
            # if torch.isnan(i).any():
            # print("NaN in params", "step:", step,
            #        "design:", design.squeeze(),
            #        "learning rate:", optim.pt_optim_args["lr"])
            # print("params:", i)
            try:
                optim.step()
            except AttributeError:
                pass

        _, loss = loss_fn(final_design, final_num_samples, evaluation=True, contrastive=False)
        if return_history:
            return loss, torch.stack(history)
        else:
            return loss


def _eig_from_ape(model, design, target_labels, ape, eig, prior_entropy_kwargs):
    mean_field = prior_entropy_kwargs.get("mean_field", True)
    if eig:
        if mean_field:
            try:
                prior_entropy = mean_field_entropy(model, [design], whitelist=target_labels)
            except NotImplemented:
                prior_entropy = monte_carlo_entropy(
                    model, design, target_labels, **prior_entropy_kwargs
                )
        else:
            prior_entropy = monte_carlo_entropy(
                model, design, target_labels, **prior_entropy_kwargs
            )
        return prior_entropy - ape
    else:
        return ape


def monte_carlo_entropy(model, design, target_labels, num_prior_samples=1000):
    # compute a MC estimate of the entropy of the prior distribution
    if isinstance(target_labels, str):
        target_labels = [target_labels]

    expanded_design = lexpand(design, num_prior_samples)
    trace = pyro.poutine.trace(model).get_trace(expanded_design)
    trace.compute_log_prob()
    lp = sum(trace.nodes[l]["log_prob"] for l in target_labels)
    return -lp.sum(0) / num_prior_samples


def _safe_mean_terms(terms):
    mask = torch.isnan(terms) | (terms == float("-inf")) | (terms == float("inf"))
    if terms.dtype is torch.float32:
        nonnan = (~mask).sum(0).float()
    elif terms.dtype is torch.float64:
        nonnan = (~mask).sum(0).double()
    terms[mask] = 0.0
    loss = terms.sum(0) / nonnan
    agg_loss = loss.sum()
    return agg_loss, loss


def _create_condition_input(design, y_dict, observation_labels):
    ys = [design]
    for l in observation_labels:
        if y_dict[l].ndim == design.ndim:
            ys.append(y_dict[l])
        else:
            ys.append(y_dict[l].unsqueeze(dim=-1))
    return torch.cat(ys, dim=-1)


class LikelihoodDataset(Dataset):
    def __init__(
        self,
        experiment,
        n_particles_per_device,
        designs=None,
        device="cuda",
        evaluation=False,
        particle_batch_size=None,
        profile=False,
        global_rank=0,
    ):
        self.experiment = experiment
        self.n_particles_per_device = n_particles_per_device
        self.device = device
        self.evaluation = evaluation
        self.profile = profile
        self.global_rank = global_rank

        if particle_batch_size is None:
            self.particle_batch_size = n_particles_per_device
        else:
            self.particle_batch_size = min(particle_batch_size, n_particles_per_device)

        if designs is None:
            self.designs = experiment.designs
        else:
            self.designs = designs

    def __len__(self):
        # We only have one "batch" of designs, so return 1.
        return 1

    def __getitem__(self, idx):
        # Process particles in batches to reduce memory usage.
        if self.particle_batch_size >= self.n_particles_per_device:
            return self._process_particles(self.n_particles_per_device)

        batch_results = []
        n_batches = (
            self.n_particles_per_device + self.particle_batch_size - 1
        ) // self.particle_batch_size

        for batch_idx in range(n_batches):
            start_idx = batch_idx * self.particle_batch_size
            end_idx = min(
                start_idx + self.particle_batch_size,
                self.n_particles_per_device,
            )
            n_particles_in_batch = end_idx - start_idx

            batch_result = self._process_particles(n_particles_in_batch)
            batch_results.append(batch_result)

            if torch.cuda.is_available() and batch_idx < n_batches - 1:
                torch.cuda.empty_cache()

        samples_list, condition_input_list, prior_log_probs_list = zip(*batch_results)
        samples = torch.cat(samples_list, dim=0)
        condition_input = torch.cat(condition_input_list, dim=0)

        if self.evaluation:
            prior_log_probs = {}
            for key in prior_log_probs_list[0].keys():
                prior_log_probs[key] = torch.cat([lp[key] for lp in prior_log_probs_list], dim=0)
            return samples, condition_input, prior_log_probs

        return samples, condition_input

    @profile_method
    def _sample_from_model(self, expanded_design):
        """Sample from the pyro model and return trace, y_dict, theta_dict."""
        with torch.no_grad():
            trace = poutine.trace(self.experiment.pyro_model).get_trace(expanded_design)
            y_dict = {l: trace.nodes[l]["value"] for l in self.experiment.observation_labels}
            theta_dict = {l: trace.nodes[l]["value"] for l in self.experiment.cosmo_params}
        return trace, y_dict, theta_dict

    @profile_method
    def _compute_prior_log_probs(self, samples, trace):
        """
        Compute prior log probabilities.

        If a learned prior_flow exists, evaluate it with the correct
        change-of-variables accounting between:
            theta-space,
            prior_flow transform space,
            current-flow transform space.

        Otherwise, use the Pyro trace prior log_probs and, when
        transform_input=True, convert them into the current NF coordinate
        space by subtracting log|dT/dtheta|.
        """
        if hasattr(self.experiment, "prior_flow") and self.experiment.prior_flow is not None:
            batch_shape = samples.shape[:-1]
            flattened_samples = samples.view(-1, samples.shape[-1])

            prior_transform_input = self.experiment.prior_flow_metadata["transform_input"]
            cur_transform_input = getattr(self.experiment, "transform_input", False)

            prior_flow_bijector = getattr(self.experiment, "prior_flow_bijector", None)
            param_bijector = getattr(self.experiment, "param_bijector", None)

            if prior_transform_input and prior_flow_bijector is None:
                raise RuntimeError(
                    "prior_flow was trained with transform_input=True but the "
                    "experiment has no prior_flow_bijector attached. "
                    "_init_param_bijector should have built one from "
                    "prior_flow_metadata['bijector_state']."
                )

            if cur_transform_input and param_bijector is None:
                raise RuntimeError(
                    "experiment.transform_input=True but no param_bijector is attached."
                )

            total_samples = flattened_samples.shape[0]
            chunk_size = min(self.particle_batch_size, total_samples)

            log_prob_all = torch.empty(
                total_samples,
                device=flattened_samples.device,
            )

            with torch.no_grad():
                for start in range(0, total_samples, chunk_size):
                    end = min(start + chunk_size, total_samples)
                    chunk_samples = flattened_samples[start:end]

                    # Step 1: evaluate prior_flow in its native input space.
                    # An unconditional PriorFlow is already a theta-space density.
                    if isinstance(self.experiment.prior_flow, PriorFlow):
                        chunk_log_prob = self.experiment.prior_flow_log_prob(chunk_samples)
                    else:
                        if prior_transform_input:
                            pf_input = self.experiment.params_to_unconstrained(
                                chunk_samples,
                                bijector_class=prior_flow_bijector,
                            )
                        else:
                            pf_input = chunk_samples

                        nominal_context = self.experiment.prior_flow_metadata["nominal_context"]
                        nominal_context = nominal_context.to(self.device)
                        expanded_context = nominal_context.unsqueeze(0).expand(end - start, -1)
                        prior_dist = self.experiment.prior_flow(expanded_context)
                        chunk_log_prob = prior_dist.log_prob(pf_input)

                    # Step 2: convert prior_flow density back to theta-space.
                    if prior_transform_input:
                        log_det_pf = self.experiment._transform_log_abs_det_flat(
                            prior_flow_bijector,
                            chunk_samples,
                        )
                        chunk_log_prob = chunk_log_prob + log_det_pf

                    # Step 3: convert theta-space density to current NF space.
                    if cur_transform_input:
                        log_det_cur = self.experiment._transform_log_abs_det_flat(
                            param_bijector,
                            chunk_samples,
                        )
                        chunk_log_prob = chunk_log_prob - log_det_cur

                    log_prob_all[start:end] = chunk_log_prob

            log_prob_all = log_prob_all.reshape(batch_shape)
            return {"joint": log_prob_all}

        sed_prior = getattr(self.experiment, "sed_prior", None)
        if sed_prior is not None:
            use_flow = sed_prior.uses_flow_prior()
            if getattr(self.experiment, "internal_prior_transform", False):
                return {"joint": sed_prior.log_prob(samples, param_names=self.experiment.cosmo_params, use_flow=True)}
            if getattr(self.experiment, "transform_input", False):
                if use_flow:
                    # Gaussianized-flow-direct: score the prior at y = T(theta) with
                    # the gaussianized flow's OWN density -- no change-of-variables.
                    # The gaussianized flow natively lives in the NF coordinates, so
                    # log p_gflow(y) is already H(y)'s integrand. We deliberately do
                    # NOT use the native-flow + analytic-Jacobian "bridge": the analytic
                    # joint Jacobian under-counts the peaked ILR marginals by ~6 nats
                    # (its density is the coarse CDF-grid slope), biasing H(y) low.
                    # transform_fn = params_to_unconstrained is the SAME forward T the
                    # guide uses (nf_loss), keeping H_prior and H_post in one y-frame.
                    if not sed_prior.has_gaussianized_flow():
                        raise RuntimeError(
                            "transform_input=True with prior_source=flow requires a "
                            "gaussianized prior flow (sed_prior_flow_gaussianized.pt). "
                            "Train it with `python -m "
                            "bedcosmo.num_visits.empirical.train_sed_prior_flow --space both`."
                        )
                    log_joint = sed_prior.log_prob_gaussianized_from_native(
                        samples,
                        self.experiment.params_to_unconstrained,
                        param_names=self.experiment.cosmo_params,
                    )
                    return {"joint": log_joint}
                # prior_source=kde + transform_input: gaussianizer already maps to
                # ~N(0,I), so use the standard-normal shortcut (no separate y-KDE).
                return {"joint": transform_input_standard_normal_log_prob(self.experiment, samples)}
            log_joint = sed_prior.log_prob(
                samples,
                param_names=self.experiment.cosmo_params,
                chunk_size=getattr(self, "particle_batch_size", None),
                use_flow=use_flow,
            )
            return {"joint": log_joint}

        if getattr(self.experiment, "transform_input", False):
            bijector = self.experiment.param_bijector

            # Joint Gaussianizer (non-empirical): NF-space prior is N(0, I).
            if bijector is not None and bijector.uses_joint_gaussianizer():
                return {"joint": transform_input_standard_normal_log_prob(self.experiment, samples)}

        # Otherwise fall back to Pyro trace log-probs. A plain Delta scores 0 there, so a
        # parameter drawn outside Pyro would silently drop its prior density from H_prior.
        for name in self.experiment.cosmo_params:
            fn = trace.nodes[name]["fn"]
            if isinstance(fn, dist.Delta) and not isinstance(fn, PresampledPrior):
                raise TypeError(
                    f"Prior site '{name}' is a plain Delta, whose log-prob is 0, so its prior "
                    "density would be missing from H_prior. Register values drawn outside "
                    "Pyro with custom_dist.PresampledPrior(value, log_density=<prior log-density>)."
                )
        trace.compute_log_prob()
        prior_log_probs = {l: trace.nodes[l]["log_prob"] for l in self.experiment.cosmo_params}

        if getattr(self.experiment, "transform_input", False):
            bijector = self.experiment.param_bijector

            total_log_det = self.experiment._transform_log_abs_det_flat(
                bijector,
                samples,
            )

            applied_transform_correction = False
            transformed_names = set(self.experiment._bijector_param_names())
            transformed_names |= set(self.experiment._joint_transform_param_name_set())

            for name in self.experiment.cosmo_params:
                if name in transformed_names and not applied_transform_correction:
                    prior_log_probs[name] = prior_log_probs[name] - total_log_det.reshape(
                        prior_log_probs[name].shape
                    )
                    applied_transform_correction = True

        return prior_log_probs

    @profile_method
    def _process_particles(self, n_particles):
        """Process a batch of particles and return results."""
        expanded_design = lexpand(self.designs, n_particles).to(self.device)

        trace, y_dict, theta_dict = self._sample_from_model(expanded_design)

        samples = torch.cat(
            [theta_dict[k].unsqueeze(dim=-1) for k in self.experiment.cosmo_params],
            dim=-1,
        )

        condition_input = _create_condition_input(
            design=expanded_design,
            y_dict=y_dict,
            observation_labels=self.experiment.observation_labels,
        )

        if self.evaluation:
            prior_log_probs = self._compute_prior_log_probs(samples, trace)
            del trace, expanded_design, y_dict, theta_dict
            return samples, condition_input, prior_log_probs

        del trace, expanded_design, y_dict, theta_dict
        return samples, condition_input
