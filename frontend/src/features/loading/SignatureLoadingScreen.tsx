import { useEffect, useState } from "react";
import { AnimatePresence, motion, useReducedMotion } from "motion/react";

interface SignatureLoadingScreenProps {
  ready: boolean;
  onComplete: () => void;
}

/**
 * Signature ModelWatch Boot Sequence — "Models Change. Stay Ahead."
 * 1. Flowing baseline data signals against dark graphite.
 * 2. One signal subtly deviates from its expected trajectory.
 * 3. Monitoring pulse sweeps left-to-right, locking onto and highlighting the anomaly.
 * 4. Morphs smoothly into the geometric ModelWatch emblem & wordmark, then exits to dashboard.
 * Target duration: ~1.6s (respects prefers-reduced-motion and actual backend readiness).
 */
export function SignatureLoadingScreen({
  ready,
  onComplete,
}: SignatureLoadingScreenProps) {
  const prefersReduced = useReducedMotion();
  const [phase, setPhase] = useState<"signals" | "scan" | "brand" | "exit">("signals");
  const [minElapsed, setMinElapsed] = useState(false);

  useEffect(() => {
    if (prefersReduced) {
      const t = setTimeout(() => {
        setMinElapsed(true);
        setPhase("brand");
      }, 400);
      return () => clearTimeout(t);
    }

    const t1 = setTimeout(() => setPhase("scan"), 420);
    const t2 = setTimeout(() => setPhase("brand"), 1020);
    const t3 = setTimeout(() => setMinElapsed(true), 1550);
    return () => {
      clearTimeout(t1);
      clearTimeout(t2);
      clearTimeout(t3);
    };
  }, [prefersReduced]);

  useEffect(() => {
    if (minElapsed && ready) {
      setPhase("exit");
      const done = setTimeout(onComplete, 320);
      return () => clearTimeout(done);
    }
  }, [minElapsed, ready, onComplete]);

  // Never block access indefinitely if backend takes slightly longer
  useEffect(() => {
    const hardCap = setTimeout(onComplete, 2600);
    return () => clearTimeout(hardCap);
  }, [onComplete]);

  return (
    <AnimatePresence>
      {phase !== "exit" && (
        <motion.div
          initial={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          transition={{ duration: 0.3, ease: "easeOut" }}
          className="fixed inset-0 z-50 flex flex-col items-center justify-center bg-[#0A0B0F] text-slate-100 select-none"
          aria-label="Loading ModelWatch"
        >
          {/* Precision grid backdrop */}
          <div
            className="pointer-events-none absolute inset-0 opacity-[0.14]"
            style={{
              backgroundImage:
                "linear-gradient(to right, #232734 1px, transparent 1px), linear-gradient(to bottom, #232734 1px, transparent 1px)",
              backgroundSize: "40px 40px",
            }}
          />

          <div className="relative flex flex-col items-center">
            <div className="relative h-36 w-[360px] sm:w-[440px] flex items-center justify-center">
              <svg
                viewBox="0 0 440 140"
                className="h-full w-full overflow-visible"
                fill="none"
              >
                {/* Expected baseline reference band */}
                <motion.rect
                  x="24"
                  y="52"
                  width="392"
                  height="36"
                  rx="4"
                  fill="#6366F1"
                  initial={{ opacity: 0 }}
                  animate={{ opacity: phase === "brand" ? 0 : 0.06 }}
                  transition={{ duration: 0.35 }}
                />

                {/* Stable signal 1 */}
                <motion.path
                  d="M 24 72 C 95 66, 150 76, 220 71 C 290 66, 355 74, 416 70"
                  stroke="#334155"
                  strokeWidth="1.5"
                  strokeDasharray="440"
                  initial={{ strokeDashoffset: 440, opacity: 0.2 }}
                  animate={{
                    strokeDashoffset: 0,
                    opacity: phase === "brand" ? 0.12 : 0.65,
                  }}
                  transition={{ duration: 0.55, ease: "easeOut" }}
                />

                {/* Stable signal 2 */}
                <motion.path
                  d="M 24 62 C 110 64, 170 59, 240 64 C 310 69, 365 61, 416 64"
                  stroke="#475569"
                  strokeWidth="1.5"
                  strokeDasharray="440"
                  initial={{ strokeDashoffset: 440, opacity: 0.2 }}
                  animate={{
                    strokeDashoffset: 0,
                    opacity: phase === "brand" ? 0.12 : 0.75,
                  }}
                  transition={{ duration: 0.6, ease: "easeOut" }}
                />

                {/* Deviating signal — shifts upward into anomaly zone */}
                <motion.path
                  d="M 24 78 C 100 76, 165 78, 225 74 C 275 70, 305 34, 348 28 C 378 24, 398 30, 416 26"
                  stroke={phase === "signals" ? "#6366F1" : "#F59E0B"}
                  strokeWidth="2.2"
                  strokeLinecap="round"
                  strokeDasharray="460"
                  initial={{ strokeDashoffset: 460 }}
                  animate={{
                    strokeDashoffset: 0,
                    opacity: phase === "brand" ? 0.18 : 1,
                  }}
                  transition={{ duration: 0.75, ease: "easeInOut" }}
                />

                {/* Monitoring scan pulse */}
                {phase === "scan" && !prefersReduced && (
                  <motion.line
                    x1="24"
                    y1="14"
                    x2="24"
                    y2="124"
                    stroke="#818CF8"
                    strokeWidth="1.5"
                    strokeDasharray="3 3"
                    initial={{ x: 0, opacity: 0 }}
                    animate={{ x: 324, opacity: [0, 1, 1, 0.3] }}
                    transition={{ duration: 0.58, ease: "easeInOut" }}
                  />
                )}

                {/* Detected anomaly target marker */}
                <motion.g
                  initial={{ scale: 0, opacity: 0 }}
                  animate={
                    phase === "scan"
                      ? { scale: 1, opacity: 1 }
                      : { scale: 0.6, opacity: 0 }
                  }
                  transition={{ duration: 0.25, delay: 0.22 }}
                  style={{ originX: "348px", originY: "28px" }}
                >
                  <circle cx="348" cy="28" r="11" stroke="#F59E0B" strokeWidth="1.2" opacity="0.45" />
                  <circle cx="348" cy="28" r="4" fill="#F59E0B" />
                </motion.g>
              </svg>

              {/* Brand emblem morph overlay */}
              <motion.div
                className="absolute inset-0 flex items-center justify-center"
                initial={{ opacity: 0, scale: 0.92 }}
                animate={{
                  opacity: phase === "brand" ? 1 : 0,
                  scale: phase === "brand" ? 1 : 0.92,
                }}
                transition={{ duration: 0.35, ease: "easeOut" }}
              >
                <div className="flex items-center gap-3.5">
                  <div className="flex h-11 w-11 items-center justify-center rounded-lg border border-indigo-500/40 bg-indigo-500/15 shadow-[0_0_24px_rgba(99,102,241,0.22)]">
                    <svg viewBox="0 0 28 28" className="h-6 w-6" fill="none">
                      <path
                        d="M3 18L9 11L14.5 16L21 7.5L25 10"
                        stroke="#818CF8"
                        strokeWidth="2.2"
                        strokeLinecap="round"
                        strokeLinejoin="round"
                      />
                      <circle cx="21" cy="7.5" r="2.5" fill="#10B981" />
                    </svg>
                  </div>
                  <div className="text-left">
                    <div className="text-2xl font-semibold tracking-tight text-slate-100">
                      Model<span className="text-indigo-400">Watch</span>
                    </div>
                    <div className="font-mono text-[11px] uppercase tracking-[0.2em] text-slate-400">
                      Models Change. Stay Ahead.
                    </div>
                  </div>
                </div>
              </motion.div>
            </div>

            {/* Subtle real initialization status */}
            <motion.div
              className="mt-4 flex items-center gap-2 font-mono text-[11px] text-slate-500"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              transition={{ delay: 0.15 }}
            >
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  ready ? "bg-emerald-400" : "bg-indigo-400 animate-pulse"
                }`}
              />
              <span>
                {phase === "signals"
                  ? "Connecting telemetry streams..."
                  : phase === "scan"
                  ? "Scanning baseline distributions..."
                  : ready
                  ? "Observability engine ready"
                  : "Hydrating monitoring workspace..."}
              </span>
            </motion.div>
          </div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
