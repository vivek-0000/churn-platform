SELECT contract, COUNT(*) n, ROUND(AVG(churned), 3) churn_rate FROM customers GROUP BY contract;
SELECT CASE WHEN tenure<=6 THEN '0-6' WHEN tenure<=12 THEN '7-12' WHEN tenure<=24 THEN '13-24' ELSE '25+' END band,
       ROUND(AVG(churned), 3) churn_rate FROM customers GROUP BY band;
SELECT ROUND(AVG(churned), 3) churn_rate FROM customers WHERE tickets_90d >= 3;
