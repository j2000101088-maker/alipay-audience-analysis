-- SQLite，输入为无表头 effect_tb 按 dt,user_id,label,dmp_id 载入的 effect 表
WITH user_group AS (
    SELECT user_id, dmp_id, MAX(label) AS any_click
    FROM effect
    GROUP BY user_id, dmp_id
)
SELECT dmp_id, COUNT(*) AS users, SUM(any_click) AS clicked,
       AVG(any_click) AS rate
FROM user_group GROUP BY dmp_id ORDER BY dmp_id;
