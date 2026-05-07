# ============================================================================
# ANALYSIS SCRIPT — R (Version 4.3+)
# Study: Influence Mechanism of Piano Teaching Strategies on Students'
#        Learning Outcomes and Cultural Participation Based on Different
#        Educational Stages
# ============================================================================
# Required packages: psych, lavaan, semTools, MASS, car, lmtest, ggplot2
# PROCESS macro for R (Hayes, 2022): https://processmacro.org
# ============================================================================

# ---- 0. SETUP ---------------------------------------------------------------
set.seed(2025)

library(psych)
library(lavaan)
library(semTools)
library(car)
library(lmtest)
library(ggplot2)

# Load data
raw   <- read.csv("data/raw_data.csv", header = TRUE)
proc  <- read.csv("data/processed_data.csv", header = TRUE)

# ============================================================================
# SECTION 1: COMPOSITE SCORE COMPUTATION
# ============================================================================

# --- Independent Variables: Piano Teaching Strategy Subscales ---------------
proc$TECH <- rowMeans(raw[, c("T1","T2","T3","T4")],   na.rm = TRUE)
proc$LIT  <- rowMeans(raw[, c("L1","L2","L3","L4")],   na.rm = TRUE)
proc$INT  <- rowMeans(raw[, c("C1","C2","C3","C4")],   na.rm = TRUE)

# --- Mediator: Learning Outcomes (two sub-dimensions + overall) -------------
proc$CS   <- rowMeans(raw[, c("LO_CS1","LO_CS2","LO_CS3")],           na.rm = TRUE)
proc$AE   <- rowMeans(raw[, c("LO_AE1","LO_AE2","LO_AE3","LO_AE4")], na.rm = TRUE)
proc$LO   <- rowMeans(raw[, c("LO_CS1","LO_CS2","LO_CS3",
                               "LO_AE1","LO_AE2","LO_AE3","LO_AE4")], na.rm = TRUE)

# --- Dependent Variable: Cultural Participation Behavior --------------------
proc$CONS_PART   <- rowMeans(raw[, c("CP1","CP2","CP3")], na.rm = TRUE)
proc$ONSITE_PART <- rowMeans(raw[, c("CP4","CP5","CP6")], na.rm = TRUE)
proc$CREAT_PART  <- rowMeans(raw[, c("CP7","CP8","CP9")], na.rm = TRUE)
proc$TOTAL_CP    <- rowMeans(raw[, paste0("CP", 1:9)],    na.rm = TRUE)

# --- Dummy Variables for Educational Stage (Reference = Primary school) -----
proc$D_JUNIOR <- as.integer(proc$educational_stage == 2)
proc$D_SENIOR <- as.integer(proc$educational_stage == 3)
proc$D_UNIV   <- as.integer(proc$educational_stage == 4)

# --- Mean-Centering of Continuous Predictors (for interaction terms) --------
proc$TECH_C <- scale(proc$TECH, center = TRUE, scale = FALSE)
proc$LIT_C  <- scale(proc$LIT,  center = TRUE, scale = FALSE)
proc$INT_C  <- scale(proc$INT,  center = TRUE, scale = FALSE)
proc$LO_C   <- scale(proc$LO,   center = TRUE, scale = FALSE)

# ============================================================================
# SECTION 2: DESCRIPTIVE STATISTICS AND CORRELATION ANALYSIS
# ============================================================================

core_vars <- proc[, c("TECH","LIT","INT","LO","TOTAL_CP",
                       "years_piano","weekly_practice_hrs")]

desc <- describe(core_vars)
print(round(desc[, c("n","mean","sd","min","max","skew","kurtosis")], 3))

# Pearson correlation matrix with significance
corr_result <- corr.test(core_vars, method = "pearson", adjust = "none")
print(round(corr_result$r, 3))   # Correlation matrix
print(round(corr_result$p, 3))   # p-value matrix

# ============================================================================
# SECTION 3: MULTICOLLINEARITY DIAGNOSTICS
# ============================================================================

# Model 3 (full model including learning outcomes)
vif_model <- lm(TOTAL_CP ~ gender + years_piano + weekly_practice_hrs +
                  TECH + LIT + INT + LO, data = proc)
vif_vals  <- vif(vif_model)
print(round(vif_vals, 3))

# ============================================================================
# SECTION 4: RELIABILITY ANALYSIS (Cronbach's Alpha)
# ============================================================================

# Teaching strategy subscales
alpha_TECH <- alpha(raw[, c("T1","T2","T3","T4")])
alpha_LIT  <- alpha(raw[, c("L1","L2","L3","L4")])
alpha_INT  <- alpha(raw[, c("C1","C2","C3","C4")])

# Learning outcome subscales
alpha_CS   <- alpha(raw[, c("LO_CS1","LO_CS2","LO_CS3")])
alpha_AE   <- alpha(raw[, c("LO_AE1","LO_AE2","LO_AE3","LO_AE4")])

# Cultural participation (total)
alpha_CP   <- alpha(raw[, paste0("CP", 1:9)])

cat("Cronbach's Alpha Summary:\n")
cat("  Technical Proficiency: ", round(alpha_TECH$total$raw_alpha, 3), "\n")
cat("  Musical Literacy:      ", round(alpha_LIT$total$raw_alpha,  3), "\n")
cat("  Interest & Creativity: ", round(alpha_INT$total$raw_alpha,  3), "\n")
cat("  Cognitive Skill Eff.:  ", round(alpha_CS$total$raw_alpha,   3), "\n")
cat("  Affective Efficacy:    ", round(alpha_AE$total$raw_alpha,   3), "\n")
cat("  Cultural Participation:", round(alpha_CP$total$raw_alpha,   3), "\n")

# ============================================================================
# SECTION 5: CONFIRMATORY FACTOR ANALYSIS (lavaan)
# ============================================================================

# --- 5a: Five-Factor Theoretical Model --------------------------------------
cfa_5f_model <- '
  # Teaching Strategy Dimensions
  TECH =~ T1 + T2 + T3 + T4
  LIT  =~ L1 + L2 + L3 + L4
  INT  =~ C1 + C2 + C3 + C4

  # Learning Outcomes (Second-order latent variable)
  CS   =~ LO_CS1 + LO_CS2 + LO_CS3
  AE   =~ LO_AE1 + LO_AE2 + LO_AE3 + LO_AE4
  LO   =~ CS + AE

  # Cultural Participation (Three sub-dimensions loaded onto one higher factor)
  CP   =~ CP1 + CP2 + CP3 + CP4 + CP5 + CP6 + CP7 + CP8 + CP9
'

fit_5f <- cfa(cfa_5f_model, data = raw, estimator = "MLR",
              std.lv = TRUE, missing = "FIML")
summary(fit_5f, fit.measures = TRUE, standardized = TRUE)

# --- 5b: Single-Factor Model (Common Method Bias Test) ----------------------
cfa_1f_model <- '
  G =~ T1 + T2 + T3 + T4 +
       L1 + L2 + L3 + L4 +
       C1 + C2 + C3 + C4 +
       LO_CS1 + LO_CS2 + LO_CS3 +
       LO_AE1 + LO_AE2 + LO_AE3 + LO_AE4 +
       CP1 + CP2 + CP3 + CP4 + CP5 + CP6 + CP7 + CP8 + CP9
'

fit_1f <- cfa(cfa_1f_model, data = raw, estimator = "MLR",
              std.lv = TRUE, missing = "FIML")
summary(fit_1f, fit.measures = TRUE, standardized = TRUE)

# Model fit comparison
compareFit(fit_5f, fit_1f)

# --- 5c: AVE and Composite Reliability --------------------------------------
# Using semTools
reliability(fit_5f)

# --- 5d: Discriminant Validity — Fornell-Larcker Criterion ------------------
# Extract correlations among latent variables
lv_cors <- lavCor(fit_5f)
print(round(lv_cors, 3))
# Square root of AVE on diagonal should exceed inter-factor correlations

# --- 5e: Common Latent Factor (CLF) Method ----------------------------------
clf_model <- '
  # Theoretical factors (same as 5a)
  TECH =~ T1 + T2 + T3 + T4
  LIT  =~ L1 + L2 + L3 + L4
  INT  =~ C1 + C2 + C3 + C4
  CS   =~ LO_CS1 + LO_CS2 + LO_CS3
  AE   =~ LO_AE1 + LO_AE2 + LO_AE3 + LO_AE4
  LO   =~ CS + AE
  CP   =~ CP1 + CP2 + CP3 + CP4 + CP5 + CP6 + CP7 + CP8 + CP9

  # Common latent factor (all indicators load onto this)
  CMB =~ T1 + T2 + T3 + T4 +
         L1 + L2 + L3 + L4 +
         C1 + C2 + C3 + C4 +
         LO_CS1 + LO_CS2 + LO_CS3 +
         LO_AE1 + LO_AE2 + LO_AE3 + LO_AE4 +
         CP1 + CP2 + CP3 + CP4 + CP5 + CP6 + CP7 + CP8 + CP9

  # CMB is orthogonal to theoretical factors
  CMB ~~ 0*TECH + 0*LIT + 0*INT + 0*LO + 0*CP
'

fit_clf <- cfa(clf_model, data = raw, estimator = "MLR",
               std.lv = TRUE, missing = "FIML")
summary(fit_clf, standardized = TRUE)

# CFI difference between 5-factor model and CLF model
delta_CFI <- fitMeasures(fit_clf, "cfi") - fitMeasures(fit_5f, "cfi")
cat("Delta CFI (CLF vs. 5-factor):", round(delta_CFI, 4), "\n")
# If |ΔCFI| < 0.01, common method bias is not a major concern.

# ============================================================================
# SECTION 6: HIERARCHICAL REGRESSION ANALYSIS
# ============================================================================

# --- Model 1: Control variables only ----------------------------------------
m1 <- lm(TOTAL_CP ~ gender + years_piano + weekly_practice_hrs,
          data = proc)
summary(m1)

# --- Model 2: Add teaching strategy dimensions ------------------------------
m2 <- lm(TOTAL_CP ~ gender + years_piano + weekly_practice_hrs +
            TECH + LIT + INT,
          data = proc)
summary(m2)

# --- Model 3: Add mediator (learning outcomes) ------------------------------
m3 <- lm(TOTAL_CP ~ gender + years_piano + weekly_practice_hrs +
            TECH + LIT + INT + LO,
          data = proc)
summary(m3)

# Incremental R² tests
anova(m1, m2)  # ΔR² from Model 1 to Model 2
anova(m2, m3)  # ΔR² from Model 2 to Model 3

# Regression assumption checks
bptest(m3)            # Breusch-Pagan heteroscedasticity test
shapiro.test(residuals(m3)[sample(length(residuals(m3)), 50)])  # Normality (subsample)
plot(m3)              # Diagnostic plots

# ============================================================================
# SECTION 7: MODERATED MEDIATION ANALYSIS (PROCESS Macro, Model 58)
# ============================================================================
# Source PROCESS: https://processmacro.org/
# process() function must be sourced before running.
# source("process.R")  # Uncomment and provide path to PROCESS R script

# PROCESS Model 58 tests moderated mediation where W moderates both
# path a (X → M) and path b (M → Y).
# Three separate runs, one per teaching strategy dimension.

# --- Run 1: Interest-Driven Creation (INT) as IV ----------------------------
# process(data = proc,
#         y    = "TOTAL_CP",
#         x    = "INT_C",
#         m    = "LO_C",
#         w    = "educational_stage",
#         model = 58,
#         boot  = 5000,
#         seed  = 2025,
#         conf  = 95,
#         plot  = 1)

# --- Run 2: Musical Literacy Immersion (LIT) as IV --------------------------
# process(data = proc,
#         y    = "TOTAL_CP",
#         x    = "LIT_C",
#         m    = "LO_C",
#         w    = "educational_stage",
#         model = 58,
#         boot  = 5000,
#         seed  = 2025,
#         conf  = 95,
#         plot  = 1)

# --- Run 3: Technical Proficiency (TECH) as IV ------------------------------
# process(data = proc,
#         y    = "TOTAL_CP",
#         x    = "TECH_C",
#         m    = "LO_C",
#         w    = "educational_stage",
#         model = 58,
#         boot  = 5000,
#         seed  = 2025,
#         conf  = 95,
#         plot  = 1)

# NOTE: PROCESS macro code is commented out because the function requires
# the proprietary process.R script (Hayes, 2022) to be sourced separately.
# All PROCESS inputs, options, and interpretive notes are documented above.
# Bootstrap sampling: 5000 resamples, 95% bias-corrected bootstrap CI.
# Reference group for educational_stage: Primary school (coded = 1).
# Continuous variables (IV and Mediator) were mean-centered prior to analysis.

# ============================================================================
# SECTION 8: SIMPLE SLOPE ANALYSIS
# ============================================================================
# Simple slopes for X → M at each level of W (educational_stage)

# Function to compute simple slope and SE for PROCESS-style interaction
simple_slope <- function(data, x_var, y_var, w_var, w_val) {
  d_sub <- data[data[[w_var]] == w_val, ]
  fit   <- lm(as.formula(paste(y_var, "~", x_var)), data = d_sub)
  coef_summary <- summary(fit)$coefficients
  slope <- coef_summary[x_var, "Estimate"]
  se    <- coef_summary[x_var, "Std. Error"]
  t_val <- coef_summary[x_var, "t value"]
  p_val <- coef_summary[x_var, "Pr(>|t|)"]
  cat(sprintf("W = %d | slope = %.3f | SE = %.3f | t = %.3f | p = %.4f\n",
              w_val, slope, se, t_val, p_val))
}

cat("\n--- Simple slopes: INT_C → LO | by educational_stage ---\n")
for (w in 1:4) simple_slope(proc, "INT_C", "LO", "educational_stage", w)

cat("\n--- Simple slopes: LIT_C → LO | by educational_stage ---\n")
for (w in 1:4) simple_slope(proc, "LIT_C", "LO", "educational_stage", w)

cat("\n--- Simple slopes: TECH_C → LO | by educational_stage ---\n")
for (w in 1:4) simple_slope(proc, "TECH_C", "LO", "educational_stage", w)

cat("\n--- Simple slopes: LO_C → TOTAL_CP | by educational_stage ---\n")
for (w in 1:4) simple_slope(proc, "LO_C", "TOTAL_CP", "educational_stage", w)

# ============================================================================
# SECTION 9: ROBUSTNESS CHECKS
# ============================================================================

# --- 9a: Sub-dimensional DVs (On-site and Creative Participation) -----------
# Re-run moderated mediation with ONSITE_PART and CREAT_PART as DV
# (See PROCESS calls in Section 7, substituting y = "ONSITE_PART"
#  and y = "CREAT_PART" respectively)

# --- 9b: Remove control variables -------------------------------------------
m2_noctl <- lm(TOTAL_CP ~ TECH + LIT + INT, data = proc)
m3_noctl <- lm(TOTAL_CP ~ TECH + LIT + INT + LO, data = proc)
summary(m2_noctl)
summary(m3_noctl)

# --- 9c: Gender subgroup analysis -------------------------------------------
proc_m <- proc[proc$gender == 1, ]
proc_f <- proc[proc$gender == 2, ]

# Re-run moderated mediation for males
# process(data = proc_m, y = "TOTAL_CP", x = "INT_C", m = "LO_C",
#         w = "educational_stage", model = 58, boot = 5000, seed = 2025)

# Re-run moderated mediation for females
# process(data = proc_f, y = "TOTAL_CP", x = "INT_C", m = "LO_C",
#         w = "educational_stage", model = 58, boot = 5000, seed = 2025)

# ============================================================================
# SECTION 10: VISUALIZATION — MODERATING EFFECT PLOTS
# ============================================================================

plot_slope <- function(data, x_var, y_var, w_var, x_label, y_label, title) {
  data[[w_var]] <- factor(data[[w_var]],
                          levels = 1:4,
                          labels = c("Primary","Junior High","Senior High","University"))
  ggplot(data, aes_string(x = x_var, y = y_var, color = w_var, group = w_var)) +
    geom_smooth(method = "lm", se = TRUE) +
    labs(title = title, x = x_label, y = y_label, color = "Educational Stage") +
    theme_bw(base_size = 13) +
    theme(legend.position = "bottom")
}

p1 <- plot_slope(proc, "INT_C",  "LO", "educational_stage",
                 "Interest & Creativity (centered)", "Learning Outcomes",
                 "Fig 3a: INT → LO by Educational Stage")

p2 <- plot_slope(proc, "LIT_C",  "LO", "educational_stage",
                 "Musical Literacy (centered)",       "Learning Outcomes",
                 "Fig 3b: LIT → LO by Educational Stage")

p3 <- plot_slope(proc, "TECH_C", "LO", "educational_stage",
                 "Technical Proficiency (centered)",  "Learning Outcomes",
                 "Fig 3c: TECH → LO by Educational Stage")

p4 <- plot_slope(proc, "LO_C",  "TOTAL_CP", "educational_stage",
                 "Learning Outcomes (centered)",      "Cultural Participation",
                 "Fig 3d: LO → CP by Educational Stage")

ggsave("fig3a_INT_LO.png",  p1, width = 7, height = 5, dpi = 300)
ggsave("fig3b_LIT_LO.png",  p2, width = 7, height = 5, dpi = 300)
ggsave("fig3c_TECH_LO.png", p3, width = 7, height = 5, dpi = 300)
ggsave("fig3d_LO_CP.png",   p4, width = 7, height = 5, dpi = 300)

# ============================================================================
# END OF ANALYSIS SCRIPT
# ============================================================================
# Session info for reproducibility:
sessionInfo()
