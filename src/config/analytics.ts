/**
 * Site analytics settings (see src/components/SiteAnalytics.astro).
 *
 * PostHog: project "AI Like I'm Five" (826392) in the Spire Cove Labs organization. The project token is public by
 * design: it can only send events, never read them. Events go to /ingest on this site, which functions/ingest
 * passes on to PostHog's US servers, so ad blockers that block posthog.com do not hide visits.
 *
 * Google Analytics: a GA4 measurement ID ("G-..."). Empty means Google Analytics stays off.
 */
export const analyticsConfig = {
  posthogToken: "phc_n9SvbYYMPFX3UczJtErM6yyfMX6dZG3UjL8wzJTffbb5",
  posthogHost: "/ingest",
  posthogUiHost: "https://us.posthog.com",
  googleAnalyticsId: "G-P1MLGFRFZ3",
};
