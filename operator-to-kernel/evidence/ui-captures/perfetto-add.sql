-- Run on the public sample or the full-H200 seed-123 PyTorch Profiler trace.
SELECT gpu.id AS gpu_slice_id, scope.track_id AS caller_track,
       op.track_id AS worker_track, node.name AS autograd_node,
       op.name AS op, api.name AS launch_api,
       extract_arg(op.arg_set_id, 'args.External id') AS external_id,
       extract_arg(gpu.arg_set_id, 'args.correlation') AS cuda_correlation,
       extract_arg(gpu.arg_set_id, 'args.grid[0]') AS grid_x,
       extract_arg(gpu.arg_set_id, 'args.block[0]') AS block_x,
       gpu.name AS kernel
FROM slice scope
JOIN slice node ON node.ts >= scope.ts AND node.ts + node.dur <= scope.ts + scope.dur
  AND node.track_id != scope.track_id AND node.name = 'torch::autograd::AccumulateGrad'
JOIN slice op ON op.track_id = node.track_id AND op.ts >= node.ts
  AND op.ts + op.dur <= node.ts + node.dur AND op.name = 'aten::add_'
JOIN slice api ON api.track_id = op.track_id AND api.ts >= op.ts
  AND api.ts + api.dur <= op.ts + op.dur AND api.name = 'cudaLaunchKernel'
  AND extract_arg(api.arg_set_id, 'args.External id') = extract_arg(op.arg_set_id, 'args.External id')
JOIN flow f ON api.id = f.slice_out
JOIN slice gpu ON gpu.id = f.slice_in AND gpu.category = 'kernel'
  AND extract_arg(gpu.arg_set_id, 'args.correlation') = extract_arg(api.arg_set_id, 'args.correlation')
WHERE scope.category = 'user_annotation' AND scope.name = 'existing_grad'
  AND gpu.name LIKE '%vectorized_elementwise_kernel<%CUDAFunctor_add<float>%'
  AND extract_arg(gpu.arg_set_id, 'args.grid[0]') = 1024
  AND extract_arg(gpu.arg_set_id, 'args.block[0]') = 128;
