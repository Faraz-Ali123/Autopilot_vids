import React from "react";
import {
  AbsoluteFill,
  interpolate,
  spring,
  useCurrentFrame,
  useVideoConfig,
} from "remotion";

export interface SceneItem {
  visual_query: string;
  duration: number;
  stat_value?: number;
  stat_label?: string;
}

export interface PhraseWord {
  text: string;
  start: number;
  end: number;
}

export interface CaptionPhrase {
  start: number;
  end: number;
  words: PhraseWord[];
}

export interface ReelMotionProps {
  title: string;
  hook: string;
  durationInSeconds: number;
  scenes: SceneItem[];
  phrases: CaptionPhrase[];
}

const ACCENTS = ["#d6b36a", "#38bdf8", "#a78bfa", "#34d399", "#f472b6"];

function cleanBeatLabel(raw: string): string {
  return raw
    .replace(/\b(animated|kinetic|card|motion|chart|clip|4k|aesthetic)\b/gi, "")
    .replace(/\s+/g, " ")
    .trim()
    .toUpperCase();
}

export const ReelMotion: React.FC<ReelMotionProps> = ({
  title = "",
  scenes = [],
  phrases = [],
  durationInSeconds = 10,
}) => {
  const frame = useCurrentFrame();
  const { fps, durationInFrames } = useVideoConfig();
  const currentTime = frame / fps;

  const safeScenes = scenes.length
    ? scenes
    : [{ visual_query: title, duration: durationInSeconds, stat_value: 88, stat_label: "Velocity" }];

  // Scale scene durations proportionally to cover exact video duration
  const rawTotal = safeScenes.reduce((acc, s) => acc + Math.max(1, Number(s.duration || 3)), 0);
  const scale = durationInSeconds / Math.max(0.1, rawTotal);

  let activeIdx = 0;
  let beatStartSec = 0;
  let beatDurSec = durationInSeconds;
  let cursor = 0;
  for (let i = 0; i < safeScenes.length; i++) {
    const dur = Math.max(1, Number(safeScenes[i].duration || 3)) * scale;
    if (currentTime >= cursor && (currentTime < cursor + dur || i === safeScenes.length - 1)) {
      activeIdx = i;
      beatStartSec = cursor;
      beatDurSec = dur;
      break;
    }
    cursor += dur;
  }

  const activeScene = safeScenes[activeIdx];
  const beatFrame = Math.max(0, frame - Math.round(beatStartSec * fps));
  const beatTotalFrames = Math.max(15, Math.round(beatDurSec * fps));

  const enterSpring = spring({
    frame: beatFrame,
    fps,
    config: { damping: 14, stiffness: 135, mass: 0.8 },
  });

  const exitOpacity = interpolate(
    beatFrame,
    [Math.max(0, beatTotalFrames - 6), beatTotalFrames],
    [1, 0.25],
    { extrapolateLeft: "clamp", extrapolateRight: "clamp" }
  );

  const accent = ACCENTS[activeIdx % ACCENTS.length];
  const headline = cleanBeatLabel(activeScene.visual_query || title) || title.toUpperCase();
  const statTarget = Number(activeScene.stat_value ?? (68 + ((activeIdx * 11) % 29)));
  const statLabel = activeScene.stat_label || "SIGNAL INDEX";
  const animatedStat = Math.round(statTarget * Math.min(1, enterSpring));

  const orbX = 540 + Math.sin(frame * 0.025) * 180;
  const orbY = 620 + Math.cos(frame * 0.02) * 140;
  const gridOffset = (frame * 1.4) % 90;

  // Find active caption phrase
  const activePhrase = phrases.find(
    (p) => currentTime >= p.start && currentTime <= p.end
  );
  let activeWordIdx = -1;
  if (activePhrase) {
    activeWordIdx = activePhrase.words.findIndex(
      (w, idx) =>
        currentTime >= w.start &&
        (idx + 1 < activePhrase.words.length
          ? currentTime < activePhrase.words[idx + 1].start
          : currentTime <= activePhrase.end)
    );
  }

  const progressPct = Math.min(100, (frame / Math.max(1, durationInFrames - 1)) * 100);

  return (
    <AbsoluteFill
      style={{
        backgroundColor: "#0a0c12",
        fontFamily: "-apple-system, BlinkMacSystemFont, Inter, Helvetica Neue, sans-serif",
        color: "#f8fafc",
        overflow: "hidden",
      }}
    >
      {/* Dynamic radial glow */}
      <AbsoluteFill
        style={{
          background: `radial-gradient(circle at ${orbX}px ${orbY}px, ${accent}33 0%, #121728 48%, #07090e 100%)`,
        }}
      />

      {/* Moving architectural grid */}
      <AbsoluteFill
        style={{
          backgroundImage:
            "linear-gradient(rgba(255,255,255,0.035) 1px, transparent 1px), linear-gradient(90deg, rgba(255,255,255,0.035) 1px, transparent 1px)",
          backgroundSize: "90px 90px",
          backgroundPosition: `0px ${gridOffset}px`,
        }}
      />

      {/* Deterministic floating particles */}
      {Array.from({ length: 24 }).map((_, idx) => {
        const px = ((idx * 173) % 980) + 50 + Math.sin(frame * 0.03 + idx) * 28;
        const py = (((idx * 251) - frame * (1.2 + (idx % 3) * 0.4)) % 1920 + 1920) % 1920;
        const size = 4 + (idx % 4) * 2;
        return (
          <div
            key={idx}
            style={{
              position: "absolute",
              left: px,
              top: py,
              width: size,
              height: size,
              borderRadius: "50%",
              backgroundColor: idx % 2 === 0 ? accent : "#ffffff",
              opacity: 0.22 + (idx % 3) * 0.1,
            }}
          />
        );
      })}

      {/* Top metadata pill */}
      <div
        style={{
          position: "absolute",
          top: 150,
          left: 72,
          right: 72,
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
        }}
      >
        <div
          style={{
            padding: "10px 20px",
            borderRadius: 999,
            border: `2px solid ${accent}66`,
            backgroundColor: "rgba(15, 19, 32, 0.8)",
            fontSize: 24,
            fontWeight: 700,
            letterSpacing: "0.08em",
            color: accent,
          }}
        >
          VISUAL ANALYSIS
        </div>
        <div
          style={{
            fontSize: 26,
            fontWeight: 700,
            color: "#94a3b8",
            letterSpacing: "0.06em",
          }}
        >
          {String(activeIdx + 1).padStart(2, "0")} / {String(safeScenes.length).padStart(2, "0")}
        </div>
      </div>

      {/* Main Spring-Physics Kinetic Card */}
      <div
        style={{
          position: "absolute",
          top: 290,
          left: 72,
          right: 72,
          padding: "48px 44px",
          borderRadius: 34,
          background: "linear-gradient(155deg, rgba(22, 27, 42, 0.92), rgba(11, 14, 24, 0.94))",
          border: `2px solid ${accent}88`,
          boxShadow: `0 28px 80px rgba(0, 0, 0, 0.65), 0 0 60px ${accent}22`,
          transform: `translateY(${(1 - enterSpring) * 44}px) scale(${0.95 + 0.05 * enterSpring})`,
          opacity: Math.min(enterSpring * 1.4, exitOpacity),
        }}
      >
        <div
          style={{
            fontSize: 24,
            fontWeight: 700,
            letterSpacing: "0.12em",
            color: accent,
            marginBottom: 18,
          }}
        >
          {statLabel}
        </div>

        <div
          style={{
            fontSize: 64,
            fontWeight: 800,
            lineHeight: 1.12,
            letterSpacing: "-0.02em",
            color: "#f8fafc",
            marginBottom: 38,
            wordBreak: "break-word",
          }}
        >
          {headline}
        </div>

        {/* Animated Stat Bar */}
        <div style={{ display: "flex", alignItems: "center", gap: 22 }}>
          <div
            style={{
              flex: 1,
              height: 18,
              borderRadius: 999,
              backgroundColor: "rgba(255,255,255,0.09)",
              overflow: "hidden",
            }}
          >
            <div
              style={{
                width: `${animatedStat}%`,
                height: "100%",
                borderRadius: 999,
                background: `linear-gradient(90deg, ${accent}, #ffffff)`,
              }}
            />
          </div>
          <div
            style={{
              fontSize: 38,
              fontWeight: 800,
              color: accent,
              minWidth: 94,
              textAlign: "right",
            }}
          >
            {animatedStat}%
          </div>
        </div>
      </div>

      {/* Synchronized Word-Highlighted Captions */}
      {activePhrase && (
        <div
          style={{
            position: "absolute",
            left: 56,
            right: 56,
            bottom: 430,
            display: "flex",
            flexWrap: "wrap",
            justifyContent: "center",
            alignItems: "center",
            gap: 16,
          }}
        >
          {activePhrase.words.map((w, idx) => {
            const isActive = idx === activeWordIdx;
            return (
              <span
                key={`${idx}-${w.text}`}
                style={{
                  fontSize: 68,
                  fontWeight: 900,
                  textTransform: "uppercase",
                  letterSpacing: "-0.01em",
                  color: isActive ? "#FFE033" : "#FFFFFF",
                  backgroundColor: isActive ? "rgba(12, 16, 28, 0.88)" : "transparent",
                  padding: isActive ? "6px 18px" : "6px 4px",
                  borderRadius: 16,
                  textShadow: "0 4px 14px rgba(0,0,0,0.9), 0 0 6px rgba(0,0,0,0.95)",
                  transform: isActive ? "scale(1.06)" : "scale(1)",
                }}
              >
                {w.text}
              </span>
            );
          })}
        </div>
      )}

      {/* Bottom progress bar */}
      <div
        style={{
          position: "absolute",
          left: 0,
          right: 0,
          bottom: 0,
          height: 10,
          backgroundColor: "rgba(255,255,255,0.1)",
        }}
      >
        <div
          style={{
            width: `${progressPct}%`,
            height: "100%",
            backgroundColor: "#FFE033",
          }}
        />
      </div>
    </AbsoluteFill>
  );
};
