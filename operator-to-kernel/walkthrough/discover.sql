-- Start here. Rank exact symbols by frequency across the whole capture.
-- SUM(dur) counts overlapped kernels separately. It is not step wall time.
SELECT name, count(*) AS launches, round(sum(dur)/1000.0, 3) AS summed_us
FROM slice
WHERE category = 'kernel'
GROUP BY name
ORDER BY launches DESC, name;
