import { useEffect, useMemo, useRef, useState } from "react";
import { TransformComponent, TransformWrapper } from "react-zoom-pan-pinch";
import { Layers, Minus, Plus, RefreshCw } from "lucide-react";
import { AuthedImage } from "@/components/common/AuthedImage";
import { useDiagnosisStore } from "@/stores/diagnosisStore";
import { cn } from "@/lib/utils";
import { parseMaskOverlay } from "@/lib/mask";

/** Draw vertebra and optional disc-gap polygons over the X-ray on a canvas. */
function MaskOverlay({ maskJson, discMaskJson, size, naturalSize }) {
  const canvasRef = useRef(null);

  // Whatever format the masks arrived in, this yields 0-1 coordinates.
  const polygons = useMemo(
    () => parseMaskOverlay(maskJson, discMaskJson, naturalSize),
    [maskJson, discMaskJson, naturalSize]
  );

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !polygons.length || !size.width) return;

    canvas.width = size.width;
    canvas.height = size.height;
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    polygons.forEach(({ kind, label, polygon }) => {
      const isDisc = kind === "disc";
      ctx.beginPath();
      polygon.forEach(([x, y], i) => {
        const px = x * canvas.width;
        const py = y * canvas.height;
        i === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py);
      });
      ctx.closePath();
      ctx.fillStyle = isDisc ? "rgba(56, 189, 248, 0.18)" : "rgba(220, 220, 220, 0.14)";
      ctx.strokeStyle = isDisc ? "rgba(56, 189, 248, 0.85)" : "rgba(230, 230, 230, 0.75)";
      ctx.lineWidth = 1.25;
      ctx.fill();
      ctx.stroke();

      // Vertebra labels sit to the left; disc labels sit to the right so they don't overlap.
      const edgeX = isDisc
        ? Math.max(...polygon.map(([x]) => x)) * canvas.width + 6
        : Math.min(...polygon.map(([x]) => x)) * canvas.width - 6;
      const middle = polygon.reduce((total, [, y]) => total + y, 0) / polygon.length;
      ctx.fillStyle = isDisc ? "rgba(125, 211, 252, 0.95)" : "rgba(240, 240, 240, 0.9)";
      ctx.font = "11px ui-sans-serif, system-ui";
      ctx.textAlign = isDisc ? "left" : "right";
      ctx.fillText(label, edgeX, middle * canvas.height + 4);
    });
  }, [polygons, size]);

  return (
    <canvas
      ref={canvasRef}
      className="pointer-events-none absolute inset-0 h-full w-full"
      aria-hidden
    />
  );
}

/**
 * Zoomable / pannable X-ray viewer with a toggleable mask overlay.
 * @param {{ src: string, maskJson?: object, discMaskJson?: object }} props
 */
export function OriginalXray({ src, maskJson, discMaskJson }) {
  const { showMask, toggleMask } = useDiagnosisStore();
  const imgRef = useRef(null);
  const [size, setSize] = useState({ width: 0, height: 0 });
  // A COCO mask carries absolute pixel coordinates; without the source
  // dimensions there is nothing to scale them against.
  const [naturalSize, setNaturalSize] = useState({ width: 0, height: 0 });

  const measure = () => {
    const img = imgRef.current;
    if (!img) return;
    setSize({ width: img.clientWidth, height: img.clientHeight });
    setNaturalSize({ width: img.naturalWidth, height: img.naturalHeight });
  };

  useEffect(() => {
    window.addEventListener("resize", measure);
    return () => window.removeEventListener("resize", measure);
  }, []);

  return (
    <TransformWrapper doubleClick={{ disabled: true }} minScale={0.6} maxScale={6}>
      {({ zoomIn, zoomOut, resetTransform }) => (
        <div className="space-y-3">
          <div className="flex items-center justify-between">
            <button
              onClick={toggleMask}
              className={cn(
                "btn px-3 py-1.5 text-xs",
                showMask
                  ? "bg-ink-700 text-ash-100"
                  : "border border-ink-600 text-ash-400 hover:text-ash-100"
              )}
              aria-pressed={showMask}
            >
              <Layers size={13} />
              Mask overlay
            </button>

            <div className="flex items-center gap-1">
              {[
                { icon: Minus, action: () => zoomOut(), label: "Zoom out" },
                { icon: Plus, action: () => zoomIn(), label: "Zoom in" },
                { icon: RefreshCw, action: () => resetTransform(), label: "Reset view" },
              ].map(({ icon: Icon, action, label }) => (
                <button
                  key={label}
                  onClick={action}
                  aria-label={label}
                  className="rounded border border-ink-600 p-1.5 text-ash-400 hover:border-ink-500 hover:text-ash-100"
                >
                  <Icon size={13} />
                </button>
              ))}
            </div>
          </div>

          <div className="overflow-hidden rounded-lg border border-ink-600 bg-black">
            <TransformComponent
              wrapperClass="!w-full"
              contentClass="!w-full flex items-center justify-center"
            >
              <div className="relative">
                <AuthedImage
                  ref={imgRef}
                  src={src}
                  onLoad={measure}
                  alt="Uploaded lateral-view lumbar X-ray"
                  className="max-h-[520px] w-auto select-none object-contain"
                />
                {showMask && (
                  <MaskOverlay
                    maskJson={maskJson}
                    discMaskJson={discMaskJson}
                    size={size}
                    naturalSize={naturalSize}
                  />
                )}
              </div>
            </TransformComponent>
          </div>
        </div>
      )}
    </TransformWrapper>
  );
}
