# API

## Building

```{eval-rst}
.. autofunction:: MixtureKit.build_moe

.. autofunction:: MixtureKit.upgrade_checkpoint
```

## Inspection and diagnostics

```{eval-rst}
.. automodule:: MixtureKit.inspect
   :members: inspect_config, inspect_checkpoint, inspect_target, doctor_report, format_inspect_report, format_doctor_report
```

## Routing

```{eval-rst}
.. automodule:: MixtureKit.routing
   :members: load_model, trace_routing, RoutingTrace, expert_names, available_devices, default_device
```

## Model cards and the Hub

```{eval-rst}
.. automodule:: MixtureKit.hub
   :members: model_card, write_model_card, push_to_hub
```

## Export

```{eval-rst}
.. automodule:: MixtureKit.export
   :members: export_native, native_config
```

## Benchmarks

```{eval-rst}
.. automodule:: MixtureKit.benchmark
   :members: run, count_parameters, main_metric
```

## Training

```{eval-rst}
.. automodule:: MixtureKit.training
   :members: moe_loss_function, load_balancing_weight, mark_trained
```

## Router calibration

```{eval-rst}
.. automodule:: MixtureKit.calibrate
   :members: calibrate_routers
```

## Expert analysis and pruning

```{eval-rst}
.. automodule:: MixtureKit.prune
   :members: analyze_experts, prune_experts
```
