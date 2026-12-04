import { Moon, Sun } from "lucide-react";
import { useThemeStore } from "@/stores/themeStore";
import { cn } from "@/lib/utils";

/**
 * Accessible dark / white mode switch with an animated icon swap.
 *
 * @param {{ className?: string, compact?: boolean }} props
 */
export function ThemeToggle({ className, compact = false }) {
  const theme = useThemeStore((state) => state.theme);
  const toggleTheme = useThemeStore((state) => state.toggleTheme);
  const isDark = theme === "dark";

  return (
    <button
      type="button"
      onClick={toggleTheme}
      role="switch"
      aria-checked={!isDark}
      aria-label={isDark ? "Switch to white mode" : "Switch to dark mode"}
      title={isDark ? "Switch to white mode" : "Switch to dark mode"}
      className={cn(
        "btn-ghost relative overflow-hidden px-3 py-1.5 text-xs",
        className
      )}
    >
      <span className="relative flex h-3.5 w-3.5 items-center justify-center">
        <Sun
          size={14}
          className={cn(
            "absolute transition-all duration-300",
            isDark
              ? "rotate-0 scale-100 opacity-100"
              : "-rotate-90 scale-0 opacity-0"
          )}
        />
        <Moon
          size={14}
          className={cn(
            "absolute transition-all duration-300",
            isDark
              ? "rotate-90 scale-0 opacity-0"
              : "rotate-0 scale-100 opacity-100"
          )}
        />
      </span>
      {!compact && <span>{isDark ? "Light" : "Dark"}</span>}
    </button>
  );
}
