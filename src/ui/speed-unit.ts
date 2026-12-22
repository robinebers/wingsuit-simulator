export interface SpeedUnit {
  label: 'km/h' | 'mph';
  /** Multiplies metres per second. */
  perMs: number;
}
const KMH: SpeedUnit = { label: 'km/h', perMs: 3.6 };
const MPH: SpeedUnit = { label: 'mph', perMs: 2.236936 };

/** The United States, the United Kingdom, Liberia and their territories. */
const MILES = new Set(
  'US AS GU MP PR UM VI GB GG IM JE AI BM FK GI GS IO KY MS PN SH TC VG LR'.split(' '),
);

/** The one speed unit for a browser language such as "en-US". A language without a region counts for its most likely one. */
export function speedUnit(language: string): SpeedUnit {
  try {
    return MILES.has(new Intl.Locale(language).maximize().region ?? '') ? MPH : KMH;
  } catch {
    return KMH;
  }
}
