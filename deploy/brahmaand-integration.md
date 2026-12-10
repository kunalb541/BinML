# Connecting `roman.bramhaand.com` to `kunalb541/Brahmaand`

The Roman·BinML broker exposes CORS-enabled endpoints matching `Brahmaand`'s exact `src/data/transients.ts` broker contract. Adding **Roman / BinML** as Brahmaand's 4th live broker (alongside ALeRCE/LSST, ALeRCE/ZTF, and ANTARES) takes 4 small edits in `kunalb541/Brahmaand`:

## 1. `src/data/transients.ts`
- Extend `Broker` and `Transient['survey']`:
  ```ts
  export type Broker = 'lsst' | 'ztf' | 'antares' | 'roman';
  // in Transient:
  survey?: 'lsst' | 'ztf' | 'mixed' | 'roman';
  ```
- Add `ROMAN_API` and `BROKER_INFO.roman`:
  ```ts
  const ROMAN_API = 'https://roman.bramhaand.com/api/v1';

  // inside BROKER_INFO:
  roman: {
    id: 'roman',
    shortLabel: 'Roman',
    displayName: 'Roman / BinML (GBTDS)',
    provider: 'roman.bramhaand.com · BinML gap-aware',
    role: 'Galactic Bulge 6-class stellar monitor',
    statusLabel: 'Roman GBTDS',
    nextLabel: 'LSST',
  },
  ```
- Extend `FID_BAND` with Roman WFI bands:
  ```ts
  export const FID_BAND = ['', 'g', 'r', 'i', 'z', 'y', 'u', 'F146', 'F087', 'F213'];
  ```
- Map BinML classes in `classGroup()`:
  ```ts
  if (u.includes('MICROLENSING') || u === 'NONPSPL' || u === 'PSPL') return 'transient';
  ```
- Dispatch `'roman'` in `fetchNear`, `fetchLightcurve`, `fetchProbabilities`, and `objectPageUrl`:
  ```ts
  // fetchNear:
  if (broker === 'roman') {
    const r = await fetch(`${ROMAN_API}/alerts?ra=${raDeg}&dec=${decDeg}&radius=${radiusDeg}&tier=ALERTS`, { signal });
    const j = await r.json();
    return (j.transients || []).map(parseSnapshotRow);
  }
  // fetchLightcurve:
  if (broker === 'roman') {
    const r = await fetch(`${ROMAN_API}/alerts/${encodeURIComponent(oid)}/lightcurve`, { signal });
    return await r.json(); // already returns { points, limits, drb, rb }
  }
  // fetchProbabilities:
  if (broker === 'roman') {
    const r = await fetch(`${ROMAN_API}/alerts/${encodeURIComponent(oid)}/probabilities?format=brahmaand`, { signal });
    return await r.json(); // already returns ClassProb[] with classifier: 'lc_classifier'
  }
  // objectPageUrl:
  if (broker === 'roman') return `https://roman.bramhaand.com/?oid=${encodeURIComponent(oid)}`;
  ```

## 2. `src/main.ts`
Add `'roman'` to `BROKER_ORDER`:
```ts
const BROKER_ORDER: Broker[] = ['lsst', 'ztf', 'antares', 'roman'];
```

## 3. `src/ui/objectPanel.ts` (optional band colours)
Add colours for Roman WFI `fid` indices `7, 8, 9` in `BAND_COLOR`:
```ts
7: '#38bdf8', // F146 wide IR
8: '#f59e0b', // F087 Z-band
9: '#f43f5e', // F213 K-band
```
SIMBAD TAP, AAVSO VSX cross-matching, Lomb–Scargle periodogram, finder charts, and CSV export in `objectPanel.ts` work automatically without further edits.

## 4. `public/transients/tonight-roman.json` (optional offline fallback)
Refresh anytime from the live broker:
```bash
curl -s https://roman.bramhaand.com/api/v1/snapshot/tonight-roman.json -o public/transients/tonight-roman.json
```
