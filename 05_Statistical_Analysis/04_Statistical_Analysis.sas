
options nodate nonumber;

%let root=/workspaces/myfolder/Snack_Sense;

libname snack "&root/02_Data_Preprocessing";

ods graphics on;


data work.stats_data;
    set snack.analysis;

    if not missing(QtySold_Model)
       and QtySold_Model >= 0
       and not missing(Price)
       and Price > 0
       and not missing(Advertised)
       and Advertised in (0,1)
       and not missing(Holiday)
       and Holiday in (0,1)
       and not missing(Weekend)
       and not missing(Product);
run;


title "Descriptive Statistics";

proc means data=work.stats_data
    n mean median mode std var min q1 q3 max
    skew kurt maxdec=3;

    var QtySold_Model Price Estimated_Revenue;
run;


title "Distribution of Quantity Sold";

proc univariate data=work.stats_data normal;
    var QtySold_Model;
    histogram QtySold_Model / normal;
run;


title "Mean Quantity Sold by Product";

proc means data=work.stats_data
    n mean median std maxdec=2;

    class Product;
    var QtySold_Model;
run;


title "T-Test: Advertised vs Not Advertised";

proc ttest data=work.stats_data;
    class Advertised;
    var QtySold_Model;
run;


title "Wilcoxon Test: Advertised vs Not Advertised";

proc npar1way data=work.stats_data wilcoxon;
    class Advertised;
    var QtySold_Model;
run;


title "T-Test: Holiday vs Non-Holiday";

proc ttest data=work.stats_data;
    class Holiday;
    var QtySold_Model;
run;


title "Wilcoxon Test: Holiday vs Non-Holiday";

proc npar1way data=work.stats_data wilcoxon;
    class Holiday;
    var QtySold_Model;
run;


title "Pearson and Spearman Correlation";

proc corr data=work.stats_data pearson spearman;
    var QtySold_Model
        Price
        Relative_Price
        Advertised
        Holiday
        Weekend
        Estimated_Revenue;
run;


title "Estimated Revenue vs Price";

proc corr data=work.stats_data pearson spearman;
    var Estimated_Revenue Price;
run;


title "Multiple Linear Regression - PROC GLM";

proc glm data=work.stats_data plots=diagnostics;

    class Product;

    model QtySold_Model =
        Price
        Advertised
        Holiday
        Weekend
        Product
        / solution;

run;

quit;


title "Poisson Regression";

ods output
    ModelFit=work.fit_pois
    ParameterEstimates=work.est_pois;

proc genmod data=work.stats_data;

    class Product;

    model QtySold_Model =
        Price
        Advertised
        Holiday
        Weekend
        Product
        / dist=poisson link=log;

run;


title "Negative Binomial Regression";

ods output
    ModelFit=work.fit_nb
    ParameterEstimates=work.est_nb;

proc genmod data=work.stats_data;

    class Product;

    model QtySold_Model =
        Price
        Advertised
        Holiday
        Weekend
        Product
        / dist=negbin link=log;

run;


data work.fit_compare;

    length Model $15;

    set work.fit_pois(in=a)
        work.fit_nb(in=b);

    if a then Model='Poisson';
    else if b then Model='NegBinomial';

    where Criterion in
        ('AIC (smaller is better)',
         'AICC (smaller is better)',
         'BIC (smaller is better)',
         'Log Likelihood');
run;


title "Poisson vs Negative Binomial Model Fit";

proc print data=work.fit_compare noobs;
    var Model Criterion Value;
run;


data work.nb_rr;

    set work.est_nb;

    where Parameter in
        ('Price','Advertised','Holiday','Weekend');

    Rate_Ratio = exp(Estimate);

    Rate_Ratio_LCL = exp(Estimate - 1.96*StdErr);

    Rate_Ratio_UCL = exp(Estimate + 1.96*StdErr);

run;


title "Negative Binomial Regression - Rate Ratios";

proc print data=work.nb_rr noobs;
    var Parameter
        Estimate
        Rate_Ratio
        Rate_Ratio_LCL
        Rate_Ratio_UCL
        ProbChiSq;
run;


title;

ods graphics off;
