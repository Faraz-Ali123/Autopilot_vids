import React from "react";
import { Composition } from "remotion";
import { ReelMotion, ReelMotionProps } from "./ReelMotion";

const DEFAULT_PROPS: ReelMotionProps = {
  title: "Why 3 AI Tools Beat 30",
  hook: "Most workflows fail from tool overload.",
  durationInSeconds: 10,
  scenes: [
    { visual_query: "3x faster workflow", duration: 3.3, stat_value: 92, stat_label: "Signal Clarity" },
    { visual_query: "single-threaded focus", duration: 3.3, stat_value: 78, stat_label: "Completion Rate" },
    { visual_query: "automated daily output", duration: 3.4, stat_value: 96, stat_label: "Consistency" },
  ],
  phrases: [],
};

export const RemotionRoot: React.FC = () => {
  return (
    <Composition
      id="ReelMotion"
      component={ReelMotion}
      durationInFrames={300}
      fps={30}
      width={1080}
      height={1920}
      defaultProps={DEFAULT_PROPS}
      calculateMetadata={({ props }) => {
        const fps = 30;
        const durationInSeconds = Math.max(2, Number(props.durationInSeconds || 10));
        return {
          durationInFrames: Math.max(30, Math.round(durationInSeconds * fps)),
          fps,
          width: 1080,
          height: 1920,
        };
      }}
    />
  );
};
