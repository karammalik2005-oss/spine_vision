import { useEffect } from "react";
import { createPortal } from "react-dom";
import { X } from "lucide-react";

/** Centered overlay dialog; closes on Escape or backdrop click. */
export function Modal({ open, onClose, title, children }) {
  useEffect(() => {
    if (!open) return;
    const onKey = (e) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);

  if (!open) return null;

  return createPortal(
    <div
      role="dialog"
      aria-modal="true"
      aria-label={title}
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 p-4 backdrop-blur-sm dark:bg-black/85"
      onClick={onClose}
    >
      <div
        className="w-full max-w-4xl max-h-[90vh] overflow-hidden rounded-xl border border-ink-600 bg-ink-950 shadow-2xl animate-fade-up dark:bg-ink-900"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="panel-header">
          <h3 className="panel-title">{title}</h3>
          <button
            onClick={onClose}
            aria-label="Close"
            className="rounded p-1 text-ash-500 transition-colors hover:text-ash-100"
          >
            <X size={16} />
          </button>
        </div>
        <div className="max-h-[75vh] overflow-auto p-4">{children}</div>
      </div>
    </div>,
    document.body
  );
}
