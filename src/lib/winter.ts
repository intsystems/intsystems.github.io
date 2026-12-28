export function winterTheme(enabled: boolean, date: string) {
  const [, month, day] = date.split("-").map(Number);
  const snow = enabled === true && (month === 12 || month === 1 || month === 2);
  const holidays = snow && (month === 12 || (month === 1 && day <= 14));
  return { snow, holidays };
}
