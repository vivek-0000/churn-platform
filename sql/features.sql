-- runs on the uploaded CSV, loaded into an in-memory SQLite table named customers
SELECT customer_id, tenure, contract, internet_service, autopay, signup_month AS month, churned,
       monthly_charges, tickets_90d, usage_score, late_payments
FROM customers
WHERE churned IN (0, 1) AND tenure IS NOT NULL AND tickets_90d IS NOT NULL
  AND usage_score IS NOT NULL AND late_payments IS NOT NULL;
