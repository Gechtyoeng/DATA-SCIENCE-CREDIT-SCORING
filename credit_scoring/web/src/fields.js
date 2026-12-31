export const usd = (n) => `$${Math.round(n).toLocaleString("en-US")}`;
export const percent = (n, digits = 0) => `${(n * 100).toFixed(digits)}%`;

// The model can never be fully sure, so never show 0% or 100%.
export const chance = (n) => (n > 0.99 ? "over 99%" : n < 0.01 ? "under 1%" : percent(n));

export const HOMES = { RENT: "Renting", MORTGAGE: "Paying a mortgage", OWN: "Owns home", OTHER: "Other" };
export const PURPOSES = {
  EDUCATION: "Education",
  MEDICAL: "Medical costs",
  VENTURE: "Starting a business",
  PERSONAL: "Personal",
  DEBTCONSOLIDATION: "Paying off other debts",
  HOMEIMPROVEMENT: "Home improvement",
};

export const NUMBERS = [
  { key: "person_income", label: "Yearly income", unit: "USD", min: 1000, max: 1000000 },
  { key: "person_emp_length", label: "Time in work", unit: "years", min: 0, max: 50 },
  { key: "loan_amnt", label: "Loan amount", unit: "USD", min: 500, max: 35000 },
];

export const LABELS = {
  person_income: "Yearly income",
  person_emp_length: "Time in work",
  loan_amnt: "Loan amount",
  person_home_ownership: "Housing",
  loan_intent: "Loan purpose",
};

export function describe(key, value) {
  if (key === "person_home_ownership") return HOMES[value];
  if (key === "loan_intent") return PURPOSES[value];
  if (key === "person_emp_length") return `${value} ${Number(value) === 1 ? "year" : "years"}`;
  return usd(value);
}

export function numberError({ min, max, unit }, text) {
  const value = Number(text);
  if (text.trim() !== "" && value >= min && value <= max) return null;
  return unit === "USD"
    ? `Enter an amount from ${usd(min)} to ${usd(max)}`
    : `Enter a number from ${min} to ${max}`;
}
