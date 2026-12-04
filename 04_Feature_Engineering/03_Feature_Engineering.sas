options nodate nonumber;

%let root=/workspaces/myfolder/Snack_Sense;
%let cutoff='28MAR2004'd;

libname snack "&root/02_Data_Preprocessing";


data work.analysis_base;
    set snack.cleaned;

    if not missing(Date)
       and not missing(Product)
       and not missing(QtySold_Model)
       and not missing(Price)
       and Price > 0
       and not missing(Advertised)
       and Advertised in (0,1)
       and not missing(Holiday)
       and Holiday in (0,1)
       and not missing(QtySold)
       and QtySold >= 0;
run;


proc sql;
    create table work.prod_price as
    select
        Product,
        mean(Price) as Product_Avg_Price
    from work.analysis_base
    where Date < &cutoff
    group by Product;
quit;


proc sort data=work.analysis_base out=work.c;
    by Product;
run;


proc sort data=work.prod_price;
    by Product;
run;


data work.c2;
    merge work.c(in=a) work.prod_price;
    by Product;

    if a;
run;


data snack.analysis;
    set work.c2;

    length
        Month_Name $3
        Weekday_Name $3
        Sales_Category $10
        Promotion_Type $14
        Role $5;

    Year = year(Date);

    Quarter = qtr(Date);

    Month = month(Date);

    Day = day(Date);

    Weekday = weekday(Date);

    Weekend = (Weekday in (1,7));

    Month_Name = put(Date, monname3.);

    Weekday_Name = put(Date, downame3.);

    Time_Index = Date - '01JAN2002'd;

    Estimated_Revenue = QtySold_Model * Price;

    if Product_Avg_Price > 0 then
        Relative_Price = Price / Product_Avg_Price;
    else
        Relative_Price = .;

    if Advertised=1 and Holiday=1 then
        Promotion_Type='Ad+Holiday';

    else if Advertised=1 then
        Promotion_Type='Ad only';

    else if Holiday=1 then
        Promotion_Type='Holiday only';

    else
        Promotion_Type='None';

    if missing(QtySold_Model) then do;
        Sales_Category = '';
        Sales_Level = .;
    end;

    else if QtySold_Model = 0 then do;
        Sales_Category = 'No Sales';
        Sales_Level = 0;
    end;

    else if QtySold_Model <= 3 then do;
        Sales_Category = 'Low';
        Sales_Level = 1;
    end;

    else if QtySold_Model <= 9 then do;
        Sales_Category = 'Medium';
        Sales_Level = 2;
    end;

    else do;
        Sales_Category = 'High';
        Sales_Level = 3;
    end;

    if Date < &cutoff then
        Role = 'TRAIN';
    else
        Role = 'TEST';

    drop Product_Avg_Price;

    format Date date9.;
run;


proc sort data=snack.analysis;
    by Date Product;
run;


title "Engineered Dataset Structure";

proc contents data=snack.analysis varnum;
run;


title "First 10 Observations";

proc print data=snack.analysis(obs=10);
run;


title "Sales Category Distribution";

proc freq data=snack.analysis;
    tables Sales_Category / missing;
run;


title "Train/Test Split by Sales Category";

proc freq data=snack.analysis;
    tables Role*Sales_Category / nocol nopercent;
run;


title "Train/Test Date Ranges";

proc means data=snack.analysis min max n;
    class Role;
    var Date;
    format Date date9.;
run;


title "Promotion Type Counts";

proc freq data=snack.analysis;
    tables Promotion_Type / missing;
run;


title "Check: Sales Category vs Quantity Ranges";

proc means data=snack.analysis min max n;
    class Sales_Category;
    var QtySold_Model;
run;


title "Summary of Engineered Features";

proc means data=snack.analysis
    n nmiss mean min max;

    var Year Quarter Month Day Weekday Weekend
        Time_Index Relative_Price Estimated_Revenue;
run;


title "Missing Values in Engineered Dataset";

proc means data=snack.analysis n nmiss;
    var QtySold_Model Price Estimated_Revenue
        Relative_Price Time_Index Sales_Level;
run;


title "Feature Engineering Summary";

proc sql;
    select
        count(*) as Total_Analysis_Rows,
        count(distinct Product) as Unique_Products,
        count(distinct Date) as Unique_Dates,
        sum(Role='TRAIN') as Training_Rows,
        sum(Role='TEST') as Testing_Rows,
        sum(Sales_Level=0) as No_Sales_Rows,
        sum(Sales_Level=1) as Low_Sales_Rows,
        sum(Sales_Level=2) as Medium_Sales_Rows,
        sum(Sales_Level=3) as High_Sales_Rows
    from snack.analysis;
quit;


proc export data=snack.analysis
    outfile="&root/04_Feature_Engineering/snacks_analysis.csv"
    dbms=csv
    replace;
run;


title "Feature Engineering Completed";

