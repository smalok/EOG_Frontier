import * as React from "react";
import { cva, type VariantProps } from "class-variance-authority";
import { cn } from "@/lib/utils";

const badgeVariants = cva(
  "inline-flex items-center gap-1.5 rounded-md border px-2 py-0.5 text-xs font-normal whitespace-nowrap",
  {
    variants: {
      variant: {
        neutral: "border-hairline bg-raised text-secondary-text",
        accent: "border-accent/25 bg-accent-muted text-accent",
        positive: "border-positive/25 bg-positive-muted text-positive",
        warning: "border-warning/25 bg-warning-muted text-warning",
        negative: "border-negative/25 bg-negative-muted text-negative",
      },
    },
    defaultVariants: {
      variant: "neutral",
    },
  },
);

export interface BadgeProps
  extends React.HTMLAttributes<HTMLSpanElement>,
    VariantProps<typeof badgeVariants> {}

export function Badge({ className, variant, ...props }: BadgeProps) {
  return (
    <span className={cn(badgeVariants({ variant }), className)} {...props} />
  );
}
