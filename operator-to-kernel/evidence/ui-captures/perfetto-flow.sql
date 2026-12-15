-- Open the public training.sample.json.gz in Perfetto and run this query.
SELECT dst.id AS slice_id, src.name AS launch_api, dst.name AS device_activity,
       extract_arg(dst.arg_set_id, 'args.External id') AS external_id,
       extract_arg(dst.arg_set_id, 'args.correlation') AS cuda_correlation,
       extract_arg(dst.arg_set_id, 'args.bytes') AS payload_bytes
FROM flow f
JOIN slice src ON src.id = f.slice_out
JOIN slice dst ON dst.id = f.slice_in
WHERE extract_arg(src.arg_set_id, 'args.correlation') = 4629;
