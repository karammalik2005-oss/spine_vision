import { create } from "zustand";

const THEME_KEY = "spine-vision-theme";
let transitionTimer = null;

const readTheme = () => {
  try {
    const stored = localStorage.getItem(THEME_KEY);
    return stored === "light" || stored === "dark" ? stored : "dark";
  } catch {
    return "dark";
  }
};

function applyTheme(theme, { animate = false } = {}) {
  if (typeof document === "undefined") return;
  const root = document.documentElement;

  if (animate) {
    root.classList.add("theme-transition");
    if (transitionTimer !== null) window.clearTimeout(transitionTimer);
    transitionTimer = window.setTimeout(() => {
      root.classList.remove("theme-transition");
      transitionTimer = null;
    }, 480);
  }

  root.classList.toggle("dark", theme === "dark");
  root.style.colorScheme = theme;
}

const initialTheme = readTheme();
applyTheme(initialTheme);

export const useThemeStore = create((set, get) => ({
  theme: initialTheme,

  setTheme: (theme) => {
    const next = theme === "light" ? "light" : "dark";
    try {
      localStorage.setItem(THEME_KEY, next);
    } catch {
      /* ignore storage errors in restricted contexts */
    }
    applyTheme(next, { animate: true });
    set({ theme: next });
  },

  toggleTheme: () => {
    const next = get().theme === "dark" ? "light" : "dark";
    get().setTheme(next);
  },
}));
