import "./globals.css";

export const metadata = {
  title: "Pediatric Wrist Fracture — Two-View Research Demo",
  description:
    "Interactive two-view pediatric wrist X-ray research prototype with calibrated scoring and Grad-CAM overlays. Research use only, not for diagnosis.",
};

export default function RootLayout({ children }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
