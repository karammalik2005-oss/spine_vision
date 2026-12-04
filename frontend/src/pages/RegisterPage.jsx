import { Navigate } from "react-router-dom";
import { RegisterForm } from "@/components/auth/RegisterForm";
import { ThemeToggle } from "@/components/common/ThemeToggle";
import { Disclaimer } from "@/components/layout/Disclaimer";
import { useAuthStore } from "@/stores/authStore";

export default function RegisterPage() {
  const user = useAuthStore((state) => state.user);
  if (user) return <Navigate to="/dashboard" replace />;

  return (
    <main className="relative flex min-h-screen flex-col items-center justify-center px-4 py-10">
      <ThemeToggle className="fixed right-4 top-4 z-30 bg-ink-900/80 backdrop-blur-sm" />
      <div className="w-full max-w-sm animate-fade-up space-y-8">
        <div className="space-y-2 text-center">
          <img src="/spine-vision-logo.svg" alt="" className="mx-auto h-12 w-12 rounded-xl transition-[filter] duration-300 dark:invert-0 invert" />
          <h1 className="text-2xl font-semibold tracking-[0.28em] text-ash-100">
            SPINE VISION
          </h1>
          <p className="text-xs uppercase tracking-[0.2em] text-ash-500">
            Create your account
          </p>
        </div>

        <div className="panel p-6">
          <RegisterForm />
        </div>

        <Disclaimer />
      </div>
    </main>
  );
}
