/**
 * Normalise a segmentation mask for rendering, whichever shape it arrived in.
 *
 * The mirror of `load_vertebrae` in ml/utils/io_helpers.py, and it accepts the
 * same two formats:
 *
 *   COCO           {"annotations": [{"segmentation": [[x, y, x, y, ...]]}]}
 *   Spine Vision   {"vertebrae": [{"label": "L1", "polygon": [[x, y], ...]}]}
 *
 * Coordinates come back normalised to 0–1 so the canvas can scale them to
 * whatever size the image is displayed at. Source pixel dimensions are taken
 * from the mask when it records them, and otherwise from the rendered image.
 *
 * @param {object} maskJson
 * @param {{ width: number, height: number }} [fallbackSize] natural image size
 * @returns {Array<{ label: string, polygon: Array<[number, number]> }>}
 */
const VERTEBRA_LEVELS = ["L1", "L2", "L3", "L4", "L5"];
const DISC_LEVELS = ["G1", "G2", "G3", "G4", "G5"];
const GENERIC_VERTEBRA = new Set(["vertebra", "vertebrae", "spine", "vertebral_body", "body"]);
const GENERIC_DISC = new Set(["disc", "discs", "disk", "disks", "ivd", "gap", "intervertebral_disc"]);

export function parseMaskVertebrae(maskJson, fallbackSize) {
  return parseMaskOverlay(maskJson, null, fallbackSize).filter((e) => e.kind === "vertebra");
}

/**
 * Parse both vertebrae and intervertebral disc polygons from optional primary
 * (`maskJson`) and disc-gap (`discMaskJson`) JSON payloads into normalised 0–1
 * polygons ready for canvas rendering.
 */
export function parseMaskOverlay(maskJson, discMaskJson, fallbackSize) {
  const fromPrimary = extractTyped(maskJson, fallbackSize, { defaultKind: "vertebra" });
  const fromDisc = extractTyped(discMaskJson, fallbackSize, { defaultKind: "disc", forceDisc: true });

  const vertebrae = labelGroup(
    fromPrimary.filter((e) => e.kind === "vertebra"),
    VERTEBRA_LEVELS,
    "V",
    [VERTEBRA_LEVELS.length]
  );
  const discs = labelGroup(
    [...fromPrimary.filter((e) => e.kind === "disc"), ...fromDisc],
    DISC_LEVELS,
    "G",
    [4, 5]
  );

  return [...vertebrae, ...discs];
}

function labelGroup(entries, defaultLevels, prefix, validLengths) {
  const sorted = [...entries].sort((a, b) => meanY(a.polygon) - meanY(b.polygon));
  const useDefault = validLengths.includes(sorted.length) && sorted.length <= defaultLevels.length;
  return sorted.map((entry, index) => ({
    ...entry,
    label: entry.label || (useDefault ? defaultLevels[index] : `${prefix}${index + 1}`),
  }));
}

function extractTyped(maskJson, fallbackSize, { defaultKind, forceDisc = false }) {
  if (!maskJson) return [];
  const source = sourceSize(maskJson, fallbackSize);
  const raw = [];

  if (maskJson.annotations?.length) {
    const categories = Object.fromEntries(
      (maskJson.categories ?? []).map((category) => [category.id, category.name ?? ""])
    );
    for (const annotation of maskJson.annotations) {
      if (!(annotation?.segmentation?.[0]?.length >= 6)) continue;
      const rawName = annotation.label || categories[annotation.category_id];
      const classified = classifyLabel(rawName, defaultKind);
      raw.push({
        kind: forceDisc ? "disc" : classified.kind,
        label: forceDisc && classified.kind === "vertebra" ? "" : classified.label,
        points: annotation.segmentation[0],
      });
    }
  } else {
    for (const vertebra of maskJson.vertebrae ?? []) {
      const classified = classifyLabel(vertebra.label, "vertebra");
      raw.push({
        kind: forceDisc ? "disc" : "vertebra",
        label: forceDisc ? "" : classified.label,
        points: vertebra.polygon ?? [],
      });
    }
    for (const disc of maskJson.discs ?? []) {
      const classified = classifyLabel(disc.label, "disc");
      raw.push({ kind: "disc", label: classified.label, points: disc.polygon ?? [] });
    }
  }

  return raw
    .map(({ kind, label, points }) => ({ kind, label, polygon: toPairs(points) }))
    .filter((entry) => entry.polygon.length >= 3)
    .map((entry) => ({ ...entry, polygon: normalise(entry.polygon, source) }));
}

function classifyLabel(rawLabel, fallbackKind) {
  const value = String(rawLabel ?? "").trim();
  const low = value.toLowerCase();
  if (!low) return { kind: fallbackKind, label: "" };
  if (GENERIC_VERTEBRA.has(low)) return { kind: "vertebra", label: "" };
  if (GENERIC_DISC.has(low)) return { kind: "disc", label: "" };

  const discPair = low.match(/^([lts]\d+)\s*[-_/]\s*([lts]\d+)$/);
  if (discPair) {
    return { kind: "disc", label: `${discPair[1].toUpperCase()}-${discPair[2].toUpperCase()}` };
  }
  if (/^[gd]\d+$/i.test(low)) return { kind: "disc", label: low.toUpperCase() };
  if (/^[lts]\d+$/i.test(low)) return { kind: "vertebra", label: value.toUpperCase() };
  if (low.includes("disc") || low.includes("disk") || low.includes("ivd") || low.includes("gap")) {
    return { kind: "disc", label: value };
  }
  return { kind: fallbackKind, label: value };
}

/** Accepts both [[x, y], ...] and the COCO flat [x, y, x, y, ...]. */
function toPairs(points) {
  if (!Array.isArray(points) || !points.length) return [];
  if (Array.isArray(points[0])) return points.filter((p) => p?.length >= 2);

  const pairs = [];
  for (let i = 0; i + 1 < points.length; i += 2) pairs.push([points[i], points[i + 1]]);
  return pairs;
}

function sourceSize(maskJson, fallbackSize) {
  const image = maskJson.images?.[0];
  const width = maskJson.imageWidth ?? image?.width ?? fallbackSize?.width ?? 0;
  const height = maskJson.imageHeight ?? image?.height ?? fallbackSize?.height ?? 0;
  return { width, height };
}

function normalise(polygon, source) {
  // Already 0–1: every coordinate inside the unit square.
  const isNormalised = polygon.every(([x, y]) => x <= 1 && y <= 1);
  if (isNormalised || !source.width || !source.height) return polygon;
  return polygon.map(([x, y]) => [x / source.width, y / source.height]);
}

const meanY = (polygon) =>
  polygon.reduce((total, [, y]) => total + y, 0) / polygon.length;
