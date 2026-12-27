import "./globals.css";

export const metadata = {
  title: "Pediatric Wrist Fracture Research Demo",
  description: "Two-view X-ray research prototype. Research use only, not for diagnosis.",
};

export default function RootLayout({ children }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
