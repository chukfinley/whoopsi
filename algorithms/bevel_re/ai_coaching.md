# Bevel "Bevel Intelligence" — AI Coaching RE

Reverse-engineered from `Payload/Superset.app/Superset` (arm64 Mach-O, 94 MB).
Method: `strings` on the binary + Swift `__swift5_types` / field-descriptor parsing
(`/tmp/swiftmeta_coaching.py`, dump at `/tmp/coaching_types_full.txt`). No Ghidra needed —
the entire data model is recoverable from Swift reflection metadata and verbatim strings.

**TL;DR**
- Branding: **"Bevel Intelligence"** (verbatim string in binary).
- The app assembles a structured **context** of the user's health data on-device, serializes it
  as **protobuf** (package `coaching.*`), and POSTs it to **Bevel's own backend**
  (`app.bevel.health` / `app.superset.health`). The LLM prompt is **NOT on-device** — it is
  built server-side. The binary contains **zero** system-prompt / persona text and **no** model id.
- Provider: **Claude (Anthropic), proxied through Bevel's backend.** No `claude-*`/`anthropic`
  string is in the client (the client never talks to Anthropic directly), but every streaming
  feature and the token-billing model are Anthropic-specific (see §C).

---

## A. Data sent to the AI — per coaching surface

The on-device context lives under the `coaching.*` protobuf package and Swift `Coaching*Context`
structs. Field lists below are the **exact** Swift stored-property names (from field descriptors).

### Top-level chat request: `CoachingChatV2RequestBody`
Sent to `api/coaching/v2/chat/` (stream open via `coachingOpenStream` / `coachingSendMessage`).
```
messages, lastMessageId, context, hints, personalizationSettings,
embeddedContexts, featureFlags, exerciseList, preferences
```
- `context` = `CoachingContext` (the full health snapshot, below)
- `personalizationSettings` = `CoachingPersonalizationSettings{ detail, tone }`
  (enums `CoachDetailOption`, `CoachToneOption` — user-chosen verbosity + voice)
- `hints` = `CoachAdditionalChatContext{ hints }` ("Add extra context or instructions for Bevel Intelligence")
- `embeddedContexts` = per-screen contexts (below)
- message content variants: `text`, `files`, `embedded`, `onboarding`, `refreshCheckIn`

### The master health snapshot: `CoachingContext`
```
currentScreen, historicalData, todayData, attributes, strengthWorkoutTemplates,
statusHistory, localeSettings, currentLocation, weatherInfo, locationMetadataHistory,
nutrientGoals, cycleTrackingContext, generatedAt
```
`CoachingHistoricalData`:
```
historicalData, targetStrainHistory, cardioLoadHistory, bioMeasurements, journal,
workouts, sleep, food, journalInsights, nutrientHistory, bioAge
```
`CoachingTodayData`:
```
date, data, targetStrainHistory, sleep, workouts, food, tonightSleep,
liveStress, liveEnergyBank
```

This snapshot is assembled by `CoachingContextFetcher`, whose dependencies enumerate every data
source pulled in: `healthDataModel, nutritionModel, userModel, journalModel, unitSettings,
nutrientGoalsFetcher, currentCalendarDayModel, calibrationService, featuresModel, hrZonesService,
coachingMetadataService, weatherHistoryFetcher`.

### On-screen / embedded contexts (sent as `embeddedContexts`, `AnyCoachingEmbeddedContext`)
Each dashboard packages a tailored slice. Full field lists:

| Context (surface) | Fields packaged for the AI |
|---|---|
| `CoachingEmbeddedHomeDashboardContext` | selectedDate, measurements, targetStrainHistory, cardioLoadHistory, sleepSessions, workouts, foodLogs, nutrientHistory, previousMessages, locationMetadataHistory, eventType, liveEnergyBank, liveStress, nutrientGoals |
| `CoachingEmbeddedRecoveryDashboardContext` | eventType, selectedDate, recentWorkouts, recentMeasurements, recentSleep, recentCardioLoadHistory, recentFood, recentNutrientHistory, recentJournalFactors, previousMessages, locationMetadataHistory, targetStrainHistory |
| `CoachingEmbeddedStrainDashboardContext` | event, selectedDate, recentWorkouts, recentMeasurements, recentSleep, recentCardioLoadHistory, previousMessages, locationMetadataHistory, targetStrainHistory |
| `CoachingEmbeddedSleepDashboardContext` | eventType, selectedDate, recentMeasurements, recentSleep, recentWorkouts, recentCardioLoadHistory, recentFood, recentNutrientHistory, recentJournalFactors, previousMessages, locationMetadataHistory |
| `CoachingEmbeddedStressDashboardContext` | eventType, selectedDate, liveStress, recentMeasurements, recentWorkouts, recentSleep, recentFood, recentNutrientHistory, recentJournalFactors, recentCardioLoadHistory, previousMessages, locationMetadataHistory |
| `CoachingEmbeddedEnergyBankDashboardContext` | eventType, selectedDate, liveEnergyBank, liveStress, recentMeasurements, recentWorkouts, recentSleep, recentFood, recentNutrientHistory, recentJournalFactors, recentCardioLoadHistory, previousMessages, locationMetadataHistory |
| `CoachingEmbeddedCycleTrackingDashboardContext` | eventType, selectedDate, currentPhaseState, upcomingPhaseState, recentFlowLogs, symptoms, activeContraception, currentCycleStatistics, nextPeriodPrediction, lastPeriodSummary, recentWorkouts, recentSleep, recentFood, recentMeasurements |
| `CoachingEmbeddedFoodContext` | food, additionalContext (`CoachingFoodAdditionalContext{ recentFood, recentWorkouts, targetSleep, nutrientGoals }`) |
| `CoachingEmbeddedSleepContext` | sleep, additionalContext (`CoachingSleepAdditionalContext{ recentFood, journalFactors, recentWorkouts, recentSleepSummaryStatistics }`) |
| `CoachingEmbeddedWorkoutContext` | workout, additionalContext (`CoachingWorkoutAdditionalContext{ personalBests, recentWorkouts }`) |
| `CoachingEmbeddedBiologyDetailsContext` | metricName, metricUnit, periodStartTimestamp, periodEndTimestamp, details, measurement |
| `CoachingEmbeddedTrendContext` | metricName, metricUnit, periodStartTimestamp, periodEndTimestamp, trendDetails, measurement |
| `CoachingFitnessDetailsEmbeddedContext` | workouts, details, periodStartTimestamp, periodEndTimestamp |

### Notification contexts (server generates proactive push copy — `api/coaching/v2/notification/generate`, `notification-async`)
Sent inside `CoachingNotificationRequest{ context, statusHistory, localeSettings,
personalizationSettings, dataTimeWindow, featureFlags, requestIdentifiers, preferences }`.

| Notification context | Fields |
|---|---|
| `CoachingMorningNotificationContext` | selectedDate, measurements, targetStrainHistory, cardioLoadHistory, sleepSessions, workouts, foodLogs, nutrientHistory, previousMessages, locationMetadataHistory |
| `CoachingTargetStrainNotificationContext` | selectedDate, measurements, targetStrainHistory, cardioLoadHistory, recentWorkouts, foodLogs, sleepSessions, nutrientHistory, mindfulnessSessions, previousMessages, locationMetadataHistory |
| `CoachingPostWorkoutNotificationContext` | selectedDate, measurements, targetStrainHistory, cardioLoadHistory, subjectWorkout, recentWorkouts, foodLogs, sleepSessions, nutrientHistory, mindfulnessSessions, previousMessages, locationMetadataHistory |
| `CoachingWindDownNotificationContext` | selectedDate, measurements, targetStrainHistory, cardioLoadHistory, currentEnergyBank, recentWorkouts, foodLogs, sleepSessions, nutrientHistory, mindfulnessSessions, previousMessages, locationMetadataHistory, nutrientGoals |

### Screen-grab context (multimodal — the app sends a screenshot!)
`CoachingScreenContext{ currentScreenshot, currentScreenDescription }` and
`CoachingInputContextPayload{ currentScreenshot, currentScreenDescription, dataInputs,
locationMetadata, selectedDay }` — the user's **current screen is captured as an image** and
shipped to the model (Claude vision).

### Files attached to the context (`AnyCoachingContextFile`)
```
healthData, journal, bio, food, liveStress, liveEnergyBank,
strengthTemplate, bioAge, cycleTracking
```
These are uploaded out-of-band as files (`api/coaching/v2/files/*`) and referenced from chat
(`CoachingChatMessageFileRefResponse{ fileId, fileName, fileMimeType, fileFlags, fileDescription }`).

### Leaf data structures actually serialized (the granular numbers the model sees)
Verbatim Swift field lists:

- `CoachingMeasurement{ type, unit, displayName, measurementClass }`,
  `CoachingMeasurementAtTime{ value, timestamp }`,
  `CoachingDataPoint{ value, timestamp, typicalRange, status, calibrationState }`
- `CoachingSleepSession{ id, sleepStart, sleepEnd, identifyingTimestamp, sessionType,
  sleepStageSegments, stageDurationSeconds, sleepNeeded, sleepScore, timeInBed, timeAsleep,
  remSleep, deepSleep, heartRateDip, sleepEfficiency, timeToFallAsleep, heartRate,
  heartRateVariability, respiratoryRate, spo2 }`
- `CoachingSleepStageSegment{ startTime, endTime, durationSeconds, stage }`
- `CoachingWorkoutData{ id, workoutStartTimestamp, workoutEndTimestamp, identifyingTimestamp,
  activityType, workoutName, workoutTypeName, strainScore, strainZones, cardioFocus,
  activeDurationSeconds, totalDurationSeconds, activeEnergyBurned, restingEnergyBurned,
  strengthWorkout, maxHeartRate, heartRateRecoveryPayload, cardioLoadImpact, distanceMetrics,
  weatherInfo, location, averageHeartRate }`
- `CoachingStrengthWorkoutSessionSet{ exerciseName, reps, weightConfiguration, durationSeconds,
  restSeconds, label }`, `CoachingStrengthWorkoutSessionOneRepMax{ exerciseName, impliedOneRepMax }`
- `CoachingFoodLog{ id, timestamp, glucoseScore, foodName, ingredients, nutrients,
  foodQualityScoreImpact }`, `CoachingNutrientAmount{ type, amount }`,
  `CoachingNutrientGoals{ macroNutrientGoalHistory, microNutrientGoals }`,
  `CoachingNutrientHistory{ days }`
- `CoachingCardioLoadDataPoint{ timestamp, atl, bufferRangeStart, optimalATLRangeStart,
  optimalATLRangeEnd, bufferRangeEnd, isCalibrating, status }`,
  `CoachingCardioLoadImpact{ isCalibrating, preWorkoutLoad, postWorkoutLoad }`
- `CoachingLiveStress{ currentStress, highestStress, lowestStress, averageStress,
  stressScoreTimes, data, calibrationState }`
- `CoachingLiveEnergyBank{ currentEnergyBank, currentEnergyBankTimestamp,
  currentEnergyBankTypicalBaseline, lastCharge, energyDrained, energyCharged, data,
  activityDeltas, calibrationState }`
- `CoachingTonightSleep{ sleepNeeded, wakeTime, bedTime, windDownTime }`
- `CoachingMindfulnessSession{ startTime, endTime, durationSeconds }`
- `CoachingIntervalPoint{ lowerBound, upperBound, timestamp }` (target-strain band history)
- `CoachingWeatherInfo{ temperature, condition, humidity, precipitation, uvIndex }`,
  `CoachingLocationMetadata{ weatherInfo, cityNameData }`
- `CoachingMultiWindowTrendAnalysisEntry{ windowSizeDays, absoluteChange, trendDirection,
  interpretation }`, `CoachingTrendStatus{ interpretation, status }`
- `BioAgeCoachingPayload{ status, overall, activity, sleep, fitness, lifestyle, blood }`
  (biological-age decomposition — see also `coaching.BioAge*` protos)
- `CoachingCycleTrackingContext{ entries, periodPredictions, contraceptionEntries,
  phaseTypicalRecoveries }` (reproductive health — gated, sourced from Apple Health)
- `CoachingEmbeddedMessage{ messageId, domain, title, message, sentAt }` (the `previousMessages`
  conversation history fed back into each context)

**Scope of data leaving the device:** measurements/biomarkers, full sleep architecture incl.
HRV/RHR/SpO2/respiratory, every workout incl. GPS location + strength set-by-set detail, food
logs incl. ingredients/macros/micros/glucose, live stress, energy-bank, cardio load (ATL), journal
factors, menstrual-cycle data, weather, **current-screen screenshots**, and bio-age components.

---

## B. Embedded prompt / instruction strings found verbatim

**No system prompt, persona, role text, or few-shot template is embedded in the binary.**
Exhaustive `strings` for `"You are"`, `"your role"`, `"coach"`, `"system prompt"`, `claude-*`,
`anthropic`, model ids, `temperature`, `max_tokens` etc. found **none**. The only user-facing
"prompt"-adjacent strings are UI/branding and one place where the *user* can inject instructions:

- `"Bevel Intelligence"`, `"All-New Bevel Intelligence"`, `"An upgraded Bevel Intelligence..."`
  (branding for the feature)
- `"Add extra context or instructions for Bevel Intelligence"` — the user-supplied `hints` field
- `"Ask anything, get personalized answers, and take action."`
- `"A personalized plan based on your goals and activity."`
- Medical disclaimer: `"Always consult with your healthcare provider for personalized advice
  about your biomarker results and any health concerns."`

Conclusion: **the actual coaching prompt is constructed entirely server-side.** The client only
ships structured data + user personalization choices.

---

## C. Model / provider + request schema

### Provider: Claude (Anthropic) via Bevel's backend
- All AI traffic goes to Bevel's own API (`app.bevel.health`, `app.superset.health`, paths
  `api/coaching/v2/*`). The client holds **no** model id and **no** Anthropic credentials/host —
  Bevel proxies the LLM server-side.
- Anthropic-specific fingerprints in the **streaming response** schema
  (`CoachingChatV2StreamPartResponse` / `CoachingChatMessageV2DataResponse`):
  - `blockStart` / `blockEnd` / `BlockStartPayload{ id, parentId }` /
    `BlockEndPayload{ id, durationMs, parentId }` → Claude **content blocks**
  - `reasoning` + `reasoningTitle` + `getReasoningSummary` + `ReasoningSummaryResponse` +
    `ChatThinkingPreferenceState` ("ThinkingPreference") → Claude **extended thinking**
  - `webSearch` / `webSearchSearching` + `CoachingChatWebSearchCitation` + `citations`
    (`CitationsPayloadResponse{ citations }`) → Claude **web_search server tool + citations**
  - `codeExecution` / `codeExecutionExecuting` + `CoachingChatCodeExecutionInputFile` →
    Claude **code_execution server tool**
  - `document` / `documentList` / `documentData` / `documentRead` → Claude **files / document blocks**
  - Token billing model `ChatMessageTokenUsageData` /
    usage payload `{ cachedInputTokens, inputTokens, outputTokens, reasoningTokens, totalTokens,
    cost, duration, timestamp }` → **prompt-caching + extended-thinking** token accounting, which
    is Anthropic's billing shape (cache-read input tokens + separate reasoning tokens).
- The combination (content blocks + extended-thinking reasoning summaries + web_search w/ citations
  + code_execution + cached input tokens) is, as of the binary's build, **specific to Anthropic's
  Claude API.** "Reportedly Claude-based" is consistent with the evidence; the client cannot reveal
  the exact `claude-*` model variant because that selection lives on Bevel's server.

### Request schema (client → Bevel backend)
Top-level RPC enum `CoachingAPIRequest` (selected): `coachingOpenStream, coachingSendMessage,
getReasoningSummary, contextFulfillment, getResearch, createScheduledEvent, getUsageStatus,
submitExtraCreditPurchase, ...`

Chat send body — `CoachingChatV2RequestBody` (see §A). Other request bodies:
- `CoachingEmbeddedRequest{ context, statusHistory, localeSettings, personalizationSettings,
  dataTimeWindow, featureFlags, preferences }` → `api/coaching/v2/embedded`
- `CoachingNotificationRequest{ context, statusHistory, localeSettings, personalizationSettings,
  dataTimeWindow, featureFlags, requestIdentifiers, preferences }` →
  `api/coaching/v2/notification/generate` (+ `notification-async`)
- `CoachingContextFulfillment{ context, source }` → `api/coaching/v2/context/fulfillment`
  (the standalone push of the full health context; serialized as protobuf — error string
  `"Failed to serialize context fulfillment proto"`, `[CoachV2] Fulfillment upload enqueue failed`)
- `CoachingFeedbackV2RequestBody{ responseId, value, category, message }` → `api/coaching/v2/feedback`

### Response schema (Bevel backend → client, streamed)
`CoachingChatV2StreamPartResponse` parts:
```
heartbeat, blockStart, blockEnd, chat, reasoning, reasoningTitle, researchPlanning, researchTask,
generatingWorkout, workout, fileOperation, fileOperationResult, foodSearchSearching, foodSearch,
foodSearchUnmatched, foodCartUpdated, foodCartFoodAdded/Removed/Updated, codeExecutionExecuting,
codeExecution, webSearchSearching, webSearch, document, documentList, documentData, documentRead,
viewResearch, viewWorkouts, viewFoodCart, checkInCreating, checkIn, checkInList, onboardingUpdated,
error, finish, metadata, abort
```
Persisted message data variants — `CoachingChatMessageV2DataResponse`:
```
block, chat, reasoning, embedded, researchTask, questions, workout, workoutGenerating,
foodCart*, fileOperation, foodSearch, codeExecution, webSearch, document*, usage, view*,
checkIn*, citations, blockAborted, suggestedResponses, onboarding, unsupported
```

### Serialization
Protobuf throughout. Every context/leaf type has a paired protobuf message under the **`coaching.*`**
package (e.g. `coaching.CoachingEmbeddedRecoveryDashboardContext`,
`coaching.BiologyDetailsContext`, `coaching.AggregationSeries`, `coaching.BioAgeOverallScore`, ...),
and the Swift↔proto bridge names are `Coaching_<Type>`.

---

## D. On-device vs server-side prompt assembly — verdict

**On-device:** assembles the structured health-data **context only** (`CoachingContextFetcher` →
`CoachingContext` + per-screen `Coaching*EmbeddedContext`/notification contexts), the user's
personalization (`detail`/`tone`), free-text `hints`, feature flags, exercise list, and optionally a
**screenshot of the current screen**. Serializes to protobuf and POSTs to Bevel's backend.

**Server-side (Bevel backend, then Claude):** the system prompt, persona, instructions, tool
definitions (web_search, code_execution, document tools), model selection, and the actual prompt
construction. None of these exist in the client binary.

So: **prompt is assembled server-side; only the data payload is assembled on-device.** The client is
a structured-data collector + a Claude-streaming renderer (blocks / thinking / citations / tools),
not a prompt builder.

---

### Confidence
- Data fields per context (§A): **high** — read directly from Swift field descriptors (exact
  stored-property names).
- No embedded prompt (§B): **high** — exhaustive strings sweep, nothing found.
- Protobuf + Bevel-backend proxy (§C): **high** — `coaching.*` proto package + host strings + proto
  serialize error strings.
- "Claude/Anthropic" specifically (§C): **medium-high** — inferred from Anthropic-specific streaming
  + billing fingerprints; the exact `claude-*` model variant is not in the client and lives on Bevel's
  server, so it cannot be quoted verbatim.
