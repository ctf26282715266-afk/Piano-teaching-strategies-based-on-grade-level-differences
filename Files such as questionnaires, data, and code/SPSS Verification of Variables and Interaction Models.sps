
SET UNICODE=ON.
GET DATA
 /TYPE=TXT
 /FILE='formal_423_SYNTHETIC.csv'
 /ENCODING='UTF8'
 /DELCASE=LINE
 /DELIMITERS="," 
 /QUALIFIER='"'
 /ARRANGEMENT=DELIMITED
 /FIRSTCASE=2
 /IMPORTCASE=ALL
 /VARIABLES=
 record_id A45
 data_origin A45
 stage F8.2
 gender F8.2
 years_piano F8.2
 years_bin F8.2
 practice_hours F8.2
 practice_bin F8.2
 T1 F8.2
 T2 F8.2
 T3 F8.2
 T4 F8.2
 L1 F8.2
 L2 F8.2
 L3 F8.2
 L4 F8.2
 C1 F8.2
 C2 F8.2
 C3 F8.2
 C4 F8.2
 CS1 F8.2
 CS2 F8.2
 CS3 F8.2
 AE1 F8.2
 AE2 F8.2
 AE3 F8.2
 AE4 F8.2
 CP_CON1 F8.2
 CP_CON2 F8.2
 CP_CON3 F8.2
 CP_ATT1 F8.2
 CP_ATT2 F8.2
 CP_ATT3 F8.2
 CP_CRE1 F8.2
 CP_CRE2 F8.2
 CP_CRE3 F8.2
 .
EXECUTE.
* Item averages; same mapping as Python principal analysis.
COMPUTE T_SCORE=MEAN(T1,T2,T3,T4).
COMPUTE L_SCORE=MEAN(L1,L2,L3,L4).
COMPUTE C_SCORE=MEAN(C1,C2,C3,C4).
COMPUTE M=MEAN(CS1,CS2,CS3,AE1,AE2,AE3,AE4).
COMPUTE Y=MEAN(CP_CON1,CP_CON2,CP_CON3,CP_ATT1,CP_ATT2,CP_ATT3,CP_CRE1,CP_CRE2,CP_CRE3).
AGGREGATE /OUTFILE=* MODE=ADDVARIABLES /BREAK=
 /T_avg=MEAN(T_SCORE)
 /L_avg=MEAN(L_SCORE)
 /C_avg=MEAN(C_SCORE)
 /M_avg=MEAN(M)
 /years_avg=MEAN(years_piano)
 /practice_avg=MEAN(practice_hours).
COMPUTE T_c=T_SCORE-T_avg.
COMPUTE L_c=L_SCORE-L_avg.
COMPUTE C_c=C_SCORE-C_avg.
COMPUTE M_c=M-M_avg.
COMPUTE years_c=years_piano-years_avg.
COMPUTE practice_c=practice_hours-practice_avg.
COMPUTE D2=(stage=2).
COMPUTE D3=(stage=3).
COMPUTE D4=(stage=4).
COMPUTE C_D2=C_c*D2.
COMPUTE C_D3=C_c*D3.
COMPUTE C_D4=C_c*D4.
COMPUTE L_D2=L_c*D2.
COMPUTE L_D3=L_c*D3.
COMPUTE L_D4=L_c*D4.
COMPUTE T_D2=T_c*D2.
COMPUTE T_D3=T_c*D3.
COMPUTE T_D4=T_c*D4.
COMPUTE M_D2=M_c*D2.
COMPUTE M_D3=M_c*D3.
COMPUTE M_D4=M_c*D4.
EXECUTE.

* Model 58 equivalent, X=C, mediator equation then outcome equation.
REGRESSION /DEPENDENT M /METHOD=ENTER C_c D2 D3 D4 C_D2 C_D3 C_D4 gender years_c practice_c L_c T_c /STATISTICS COEFF R ANOVA CI(95).
REGRESSION /DEPENDENT Y /METHOD=ENTER C_c M_c D2 D3 D4 M_D2 M_D3 M_D4 gender years_c practice_c L_c T_c /STATISTICS COEFF R ANOVA CI(95).

* X=L; compare with Python regression coefficients for focal L.
REGRESSION /DEPENDENT M /METHOD=ENTER L_c D2 D3 D4 L_D2 L_D3 L_D4 gender years_c practice_c C_c T_c /STATISTICS COEFF R ANOVA CI(95).
REGRESSION /DEPENDENT Y /METHOD=ENTER L_c M_c D2 D3 D4 M_D2 M_D3 M_D4 gender years_c practice_c C_c T_c /STATISTICS COEFF R ANOVA CI(95).

* X=T; compare with Python regression coefficients for focal T.
REGRESSION /DEPENDENT M /METHOD=ENTER T_c D2 D3 D4 T_D2 T_D3 T_D4 gender years_c practice_c C_c L_c /STATISTICS COEFF R ANOVA CI(95).
REGRESSION /DEPENDENT Y /METHOD=ENTER T_c M_c D2 D3 D4 M_D2 M_D3 M_D4 gender years_c practice_c C_c L_c /STATISTICS COEFF R ANOVA CI(95).
