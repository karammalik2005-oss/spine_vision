import { useCallback } from "react";
import { useDropzone } from "react-dropzone";
import { Check, Code2, FileJson, Sparkles, UploadCloud, X } from "lucide-react";
import { toast } from "sonner";
import { ACCEPTED_FILES, ACCEPTED_MASK_FILES, MAX_FILE_BYTES } from "@/lib/constants";
import { useDiagnosisStore } from "@/stores/diagnosisStore";
import { cn, formatBytes } from "@/lib/utils";

const SUPPORTED_FORMATS = ["PNG", "JPG", "DICOM"];

const ANALYSIS_STEPS = [
  "Lumbar lordosis",
  "Vertebral slip",
  "Compression fracture",
  "Disc degeneration",
  "Herniated disc",
];

/** Drag-and-drop targets for the X-ray and its segmentation masks. */
export function UploadZone() {
  const {
    pendingFile,
    pendingMask,
    pendingDiscMask,
    setPendingFile,
    setPendingMask,
    setPendingDiscMask,
    clearPendingMask,
    clearPendingDiscMask,
    devMode,
    toggleDevMode,
  } = useDiagnosisStore();

  const onDropImage = useCallback(
    (accepted, rejected) => {
      if (rejected.length) {
        const reason = rejected[0].errors[0];
        toast.error(
          reason.code === "file-too-large"
            ? `File exceeds ${formatBytes(MAX_FILE_BYTES)}`
            : "Unsupported file type — use PNG, JPG or DICOM"
        );
        return;
      }
      if (accepted[0]) setPendingFile(accepted[0]);
    },
    [setPendingFile]
  );

  const makeJsonDrop = useCallback(
    (setter) => (accepted, rejected) => {
      if (rejected.length) {
        toast.error("The mask must be a .json file");
        return;
      }
      if (accepted[0]) setter(accepted[0]);
    },
    []
  );

  const image = useDropzone({
    onDrop: onDropImage,
    accept: ACCEPTED_FILES,
    maxSize: MAX_FILE_BYTES,
    multiple: false,
  });

  const mask = useDropzone({
    onDrop: makeJsonDrop(setPendingMask),
    accept: ACCEPTED_MASK_FILES,
    maxSize: MAX_FILE_BYTES,
    multiple: false,
  });

  const discMask = useDropzone({
    onDrop: makeJsonDrop(setPendingDiscMask),
    accept: ACCEPTED_MASK_FILES,
    maxSize: MAX_FILE_BYTES,
    multiple: false,
  });

  return (
    <div className="space-y-4">
      {/* Step 1 — the radiograph */}
      <section className="space-y-2">
        <StepLabel index={1} done={Boolean(pendingFile)}>
          Lumbar X-ray
        </StepLabel>

        <div
          {...image.getRootProps()}
          role="button"
          tabIndex={0}
          aria-label="Upload a lumbar X-ray image"
          className={cn(
            "flex cursor-pointer flex-col items-center justify-center gap-2 rounded-xl border border-dashed px-4 py-7 text-center transition-colors",
            image.isDragActive
              ? "border-ash-300 bg-ink-800"
              : "border-ink-600 bg-ink-900 hover:border-ink-500 hover:bg-ink-850"
          )}
        >
          <input {...image.getInputProps()} />
          <UploadCloud size={22} className="text-ash-500" />
          <p className="text-sm font-medium text-ash-100">
            {image.isDragActive ? "Release to attach" : "Upload Lumbar X-Ray"}
          </p>
          <p className="text-xs text-ash-400">
            Drag &amp; drop your lateral view radiograph
          </p>
          <p className="text-[0.7rem] text-ash-500">or click to browse</p>
        </div>
      </section>

      {/* Step 2 — the vertebra mask. Normally the model makes it; the developer
          switch replaces that with a file of your own. */}
      <section className="space-y-2">
        <StepLabel index={2} done={devMode ? Boolean(pendingMask) : Boolean(pendingFile)}>
          Vertebrae mask
        </StepLabel>

        {devMode ? (
          <>
            <MaskDropSlot
              file={pendingMask}
              onClear={clearPendingMask}
              dropzone={mask}
              label="Upload vertebra mask JSON"
              hint="COCO annotations, vertebra polygons, or combined mask"
              ariaLabel="Upload the vertebra segmentation mask JSON"
            />
            <p className="text-[0.7rem] leading-snug text-ash-500">
              Automatic segmentation is skipped. The mask you upload is used
              exactly as given.
            </p>
          </>
        ) : (
          <div className="flex items-start gap-2.5 rounded-xl border border-ink-600 bg-ink-850 px-3 py-3">
            <Sparkles size={15} className="mt-0.5 shrink-0 text-ash-400" />
            <div className="space-y-0.5">
              <p className="text-xs text-ash-200">Generated automatically</p>
              <p className="text-[0.7rem] leading-snug text-ash-500">
                The model outlines L1&ndash;L5 from your X-ray when you press
                Proceed. This adds a few seconds.
              </p>
            </div>
          </div>
        )}
      </section>

      {/* Step 3 — the disc-gap mask. Normally the model generates G1–G4;
          the developer switch allows overriding with a manual JSON file. */}
      <section className="space-y-2">
        <StepLabel index={3} done={devMode ? Boolean(pendingDiscMask) : Boolean(pendingFile)}>
          Disc-gap mask
        </StepLabel>

        {devMode ? (
          <>
            <MaskDropSlot
              file={pendingDiscMask}
              onClear={clearPendingDiscMask}
              dropzone={discMask}
              label="Upload disc-gap mask JSON (optional)"
              hint="COCO disc contours (G1–G4) or {discs: [...]} polygons"
              ariaLabel="Upload the disc-gap segmentation mask JSON"
            />
            <p className="text-[0.7rem] leading-snug text-ash-500">
              Optional override. Labels G1&ndash;G4 (or reused L1&ndash;L4) normalize to G1&ndash;G4;
              leave empty to let automatic gap segmentation run instead.
            </p>
          </>
        ) : (
          <div className="flex items-start gap-2.5 rounded-xl border border-ink-600 bg-ink-850 px-3 py-3">
            <Sparkles size={15} className="mt-0.5 shrink-0 text-ash-400" />
            <div className="space-y-0.5">
              <p className="text-xs text-ash-200">Generated automatically</p>
              <p className="text-[0.7rem] leading-snug text-ash-500">
                The model outlines intervertebral gaps G1&ndash;G4 from your X-ray
                when you press Proceed, feeding Disc Degeneration &amp; Herniated Disc.
              </p>
            </div>
          </div>
        )}
      </section>

      <div className="grid gap-3 border-t border-ink-600 pt-3 sm:grid-cols-2">
        <div className="space-y-1.5">
          <p className="text-[0.7rem] uppercase tracking-[0.14em] text-ash-500">
            Supported
          </p>
          <ul className="space-y-1">
            {SUPPORTED_FORMATS.map((format) => (
              <li
                key={format}
                className="flex items-center gap-1.5 text-xs text-ash-300"
              >
                <Check size={12} className="shrink-0 text-ash-500" />
                {format}
              </li>
            ))}
          </ul>
        </div>

        <div className="space-y-1.5">
          <p className="text-[0.7rem] uppercase tracking-[0.14em] text-ash-500">
            Maximum size
          </p>
          <p className="text-xs text-ash-300">{formatBytes(MAX_FILE_BYTES)}</p>
        </div>
      </div>

      <div className="border-t border-ink-600 pt-3">
        <button
          type="button"
          onClick={toggleDevMode}
          aria-pressed={devMode}
          className={cn(
            "flex items-center gap-1.5 text-[0.7rem] uppercase tracking-[0.14em] transition-colors",
            devMode ? "text-ash-300" : "text-ash-500 hover:text-ash-300"
          )}
        >
          <Code2 size={12} className="shrink-0" />
          Developer only
          <span
            className={cn(
              "ml-1 rounded border px-1.5 py-0.5 text-[0.6rem] normal-case tracking-normal",
              devMode
                ? "border-ash-500 text-ash-200"
                : "border-ink-600 text-ash-500"
            )}
          >
            {devMode ? "manual masks" : "off"}
          </span>
        </button>
      </div>

      <div className="space-y-1.5 border-t border-ink-600 pt-3">
        <p className="text-[0.7rem] uppercase tracking-[0.14em] text-ash-500">
          AI will analyze
        </p>
        <ul className="grid gap-1">
          {ANALYSIS_STEPS.map((step) => (
            <li
              key={step}
              className="flex items-center gap-1.5 text-xs text-ash-300"
            >
              <span
                aria-hidden
                className="h-1 w-1 shrink-0 rounded-full bg-ash-500"
              />
              {step}
            </li>
          ))}
        </ul>
      </div>
    </div>
  );
}

/** Shared JSON mask file dropzone / selected chip. */
function MaskDropSlot({ file, onClear, dropzone, label, hint, ariaLabel }) {
  if (file) {
    return (
      <div className="flex items-center gap-2.5 rounded-xl border border-ink-600 bg-ink-850 px-3 py-2.5">
        <FileJson size={16} className="shrink-0 text-ash-400" />
        <div className="min-w-0 flex-1">
          <p className="truncate text-xs text-ash-100">{file.name}</p>
          <p className="text-[0.7rem] text-ash-500">{formatBytes(file.size)}</p>
        </div>
        <button
          onClick={onClear}
          aria-label={`Remove ${label}`}
          className="shrink-0 text-ash-500 hover:text-ash-100"
        >
          <X size={14} />
        </button>
      </div>
    );
  }

  return (
    <div
      {...dropzone.getRootProps()}
      role="button"
      tabIndex={0}
      aria-label={ariaLabel}
      className={cn(
        "flex cursor-pointer flex-col items-center justify-center gap-1.5 rounded-xl border border-dashed px-4 py-5 text-center transition-colors",
        dropzone.isDragActive
          ? "border-ash-300 bg-ink-800"
          : "border-ink-600 bg-ink-900 hover:border-ink-500 hover:bg-ink-850"
      )}
    >
      <input {...dropzone.getInputProps()} />
      <FileJson size={18} className="text-ash-500" />
      <p className="text-xs font-medium text-ash-100">{label}</p>
      <p className="text-[0.7rem] text-ash-500">{hint}</p>
    </div>
  );
}

/** Numbered step heading that ticks over once its file is staged. */
function StepLabel({ index, done, children }) {
  return (
    <div className="flex items-center gap-2">
      <span
        className={cn(
          "flex h-4 w-4 shrink-0 items-center justify-center rounded-full border text-[0.6rem]",
          done ? "border-ash-300 text-ash-100" : "border-ink-500 text-ash-500"
        )}
      >
        {done ? <Check size={9} /> : index}
      </span>
      <p className="text-[0.7rem] uppercase tracking-[0.14em] text-ash-500">
        {children}
      </p>
    </div>
  );
}
