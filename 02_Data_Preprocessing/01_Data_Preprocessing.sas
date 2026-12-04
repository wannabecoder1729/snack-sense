
options nodate nonumber;

%let root=/workspaces/myfolder/Snack_Sense;

libname snack "&root/02_Data_Preprocessing";

filename check "&root/01_Data_Collection/snacks_original.csv";

%put NOTE: Project root is &root;
%put NOTE: CSV file exists = %sysfunc(fexist(check));

filename check clear;


proc import
    datafile="&root/01_Data_Collection/snacks_original.csv"
    out=snack.raw
    dbms=csv
    replace;
    guessingrows=max;
run;


title "Dataset Structure";

proc contents data=snack.raw;
run;


title "First 15 Observations";

proc print data=snack.raw(obs=15);
run;


title "Unique Products and Dates";

proc sql;
    select
        count(*) as Total_Rows,
        count(distinct Product) as Unique_Products,
        count(distinct Date) as Unique_Dates,
        min(Date) as First_Date format=date9.,
        max(Date) as Last_Date format=date9.
    from snack.raw;
quit;


title "Missing Values";

proc means data=snack.raw n nmiss;
    var QtySold Price Advertised Holiday Date;
run;


proc sql;
    select
        sum(missing(Product)) as Missing_Product
    from snack.raw;
quit;


title "Duplicate Date and Product Pairs";

proc sort data=snack.raw
    out=work.nodup
    nodupkey
    dupout=work.dups;
    by Date Product;
run;


proc sql;
    select count(*) as Duplicate_Rows
    from work.dups;
quit;


title "Binary Variable Validation";

proc freq data=snack.raw;
    tables Advertised Holiday / missing;
run;


title "Price Validation";

proc means data=snack.raw n min max mean;
    var Price;
run;


proc sql;
    select
        sum(Price <= 0) as Invalid_Price_Rows
    from snack.raw;
quit;


title "Zero, Negative and Fractional Quantities";

proc sql;
    select
        sum(QtySold = 0) as Zero_Sales,
        sum(QtySold < 0) as Negative_Qty,
        sum(QtySold ne round(QtySold)) as Fractional_Qty
    from snack.raw;
quit;


title "Negative Quantity Records";

proc print data=snack.raw;
    where QtySold < 0;
run;


title "Fractional Quantity Records";

proc print data=snack.raw;
    where QtySold ne round(QtySold);
run;


title "IQR Outlier Investigation";

proc means data=snack.raw q1 q3 qrange noprint;
    var QtySold;
    output out=work.q
        q1=q1
        q3=q3
        qrange=iqr;
run;


%let upper=.;

data _null_;
    set work.q;
    call symputx('upper', q3 + 1.5*iqr);
run;

%put NOTE: Upper Outlier Fence = &upper;


proc sql;
    select count(*) as Rows_Above_Upper_Fence
    from snack.raw
    where QtySold > &upper;
quit;


title "Top 15 Highest Quantities";

proc sort data=snack.raw out=work.top;
    by descending QtySold;
run;


proc print data=work.top(obs=15);
    var Product Date QtySold Price Advertised Holiday;
run;


data snack.cleaned;
    set snack.raw;

    Negative_Flag = (QtySold < 0);

    Fraction_Flag = (QtySold ne round(QtySold));

    Invalid_Price_Flag = (Price <= 0);

    Invalid_Advertised_Flag =
        (Advertised not in (0,1));

    Invalid_Holiday_Flag =
        (Holiday not in (0,1));

    Missing_Date_Flag = missing(Date);

    Missing_Product_Flag = missing(Product);

    if missing(QtySold) then
        QtySold_Model = .;
    else
        QtySold_Model = max(0, round(QtySold));

    if Invalid_Price_Flag or
       Invalid_Advertised_Flag or
       Invalid_Holiday_Flag or
       Missing_Date_Flag or
       Missing_Product_Flag then
        put "WARNING: Invalid observation " _N_=;
run;


title "Before Cleaning";

proc means data=snack.raw n nmiss min max mean median;
    var QtySold Price;
run;


title "After Cleaning";

proc means data=snack.cleaned n nmiss min max mean median;
    var QtySold_Model Price;
run;


title "Rows Before and After";

proc sql;
    select
        (select count(*) from snack.raw) as Rows_Before,
        (select count(*) from snack.cleaned) as Rows_After,
        (select sum(Negative_Flag) from snack.cleaned) as Negative_Flagged,
        (select sum(Fraction_Flag) from snack.cleaned) as Fractional_Flagged,
        (select sum(Invalid_Price_Flag) from snack.cleaned) as Invalid_Prices
    from snack.raw(obs=1);
quit;


proc export data=snack.cleaned
    outfile="&root/02_Data_Preprocessing/snacks_cleaned.csv"
    dbms=csv
    replace;
run;


title "Data Preprocessing Completed";
