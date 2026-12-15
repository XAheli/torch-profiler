-- Change the name pattern for a different workload. Each row is one
-- incoming flow, or an unmatched GPU event if no flow was recorded.
WITH candidates AS (
  SELECT id, name, ts, arg_set_id,
         count(*) OVER (PARTITION BY name) AS same_symbol,
         printf('%d,%d,%d / %d,%d,%d',
           extract_arg(arg_set_id,'args.grid[0]'), extract_arg(arg_set_id,'args.grid[1]'),
           extract_arg(arg_set_id,'args.grid[2]'), extract_arg(arg_set_id,'args.block[0]'),
           extract_arg(arg_set_id,'args.block[1]'), extract_arg(arg_set_id,'args.block[2]')) AS geometry
  FROM slice
  WHERE category='kernel' AND name LIKE '%vectorized_elementwise_kernel%CUDAFunctor_add<float>%'
), launches AS (
  SELECT *, count(*) OVER (PARTITION BY name, geometry) AS same_geometry
  FROM candidates
)
SELECT g.id AS gpu_slice, g.same_symbol, g.geometry, g.same_geometry,
       extract_arg(g.arg_set_id,'args.correlation') AS correlation,
       extract_arg(g.arg_set_id,'args.External id') AS external_id,
       api.track_id AS submit_track, api.name AS launch_api,
       op.name AS operator, parent.name AS parent, g.name AS kernel
FROM launches g
LEFT JOIN flow f ON f.slice_in=g.id
LEFT JOIN slice api ON api.id=f.slice_out AND api.category IN ('cuda_runtime','cuda_driver')
  AND extract_arg(api.arg_set_id,'args.correlation')=extract_arg(g.arg_set_id,'args.correlation')
LEFT JOIN slice op ON op.id IN (SELECT id FROM ancestor_slice(api.id))
  AND op.category='cpu_op'
  AND extract_arg(op.arg_set_id,'args.External id')=extract_arg(g.arg_set_id,'args.External id')
  AND extract_arg(api.arg_set_id,'args.External id')=extract_arg(g.arg_set_id,'args.External id')
LEFT JOIN slice parent ON parent.id=op.parent_id
ORDER BY g.name, g.ts, g.id;
