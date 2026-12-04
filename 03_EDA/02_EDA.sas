
options nodate nonumber;

%let root=/workspaces/myfolder/Snack_Sense;

libname snack "&root/02_Data_Preprocessing";

ods graphics on / width=8in height=5in;

proc format;
    value wkd
        1='Sun'
        2='Mon'
        3='Tue'
        4='Wed'
        5='Thu'
        6='Fri'
        7='Sat';
run;

data work.eda;
    set snack.cleaned;

    Weekday_Num = weekday(Date);

    Weekend = (Weekday_Num in (1,7));

    Year_Month = intnx('month', Date, 0, 'b');

    Revenue = QtySold_Model * Price;

    format Year_Month monyy7.
           Weekday_Num wkd.;
run;

title "Distribution of Quantity Sold";

proc sgplot data=work.eda;
    histogram QtySold_Model / binwidth=2;
    density QtySold_Model / type=kernel;

    xaxis label="Quantity Sold per Product-Day";
    yaxis label="Frequency";
run;


title "Distribution of Price";

proc sgplot data=work.eda;
    histogram Price;

    xaxis label="Price";
    yaxis label="Frequency";
run;


title "Total Quantity Sold by Product";

proc sgplot data=work.eda;
    hbar Product /
        response=QtySold_Model
        stat=sum
        categoryorder=respdesc;

    xaxis label="Total Units Sold";
run;


proc sql;
    create table work.daily as
    select
        Date,
        sum(QtySold_Model) as Units,
        sum(Revenue) as Revenue
    from work.eda
    group by Date
    order by Date;
quit;


title "Daily Total Quantity Sold";

proc sgplot data=work.daily;
    series x=Date y=Units;

    xaxis label="Date";
    yaxis label="Total Units per Day";
run;


proc sql;
    create table work.monthly as
    select
        Year_Month,
        sum(QtySold_Model) as Units,
        sum(Revenue) as Revenue
    from work.eda
    group by Year_Month
    order by Year_Month;
quit;


title "Monthly Total Quantity Sold";

proc sgplot data=work.monthly;
    series x=Year_Month y=Units / markers;

    xaxis label="Month";
    yaxis label="Total Units per Month";
run;


title "Mean Quantity Sold by Weekday";

proc sgplot data=work.eda;
    vbar Weekday_Num /
        response=QtySold_Model
        stat=mean;

    xaxis label="Day of Week";
    yaxis label="Mean Units per Product-Day";
run;


title "Weekend vs Weekday Summary";

proc means data=work.eda n mean median std;
    class Weekend;
    var QtySold_Model;
run;


title "Quantity Sold: Advertised vs Not Advertised";

proc sgplot data=work.eda;
    vbox QtySold_Model / category=Advertised;

    xaxis label="Advertised (0=No, 1=Yes)";
    yaxis label="Quantity Sold";
run;


title "Advertising Sales Summary";

proc means data=work.eda n mean median std;
    class Advertised;
    var QtySold_Model;
run;


title "Quantity Sold: Holiday vs Non-Holiday";

proc sgplot data=work.eda;
    vbox QtySold_Model / category=Holiday;

    xaxis label="Holiday (0=No, 1=Yes)";
    yaxis label="Quantity Sold";
run;


title "Holiday Sales Summary";

proc means data=work.eda n mean median std;
    class Holiday;
    var QtySold_Model;
run;


title "Quantity Sold Distribution by Product";

proc sgplot data=work.eda;
    hbox QtySold_Model / category=Product;

    xaxis label="Quantity Sold";
run;


proc sql;
    create table work.prod_rev as
    select
        Product,
        sum(Revenue) as Total_Revenue,
        mean(QtySold_Model) as Avg_Qty,
        mean(Price) as Avg_Price
    from work.eda
    group by Product
    order by Total_Revenue desc;
quit;


title "Estimated Revenue by Product";

proc sgplot data=work.prod_rev;
    hbar Product /
        response=Total_Revenue
        stat=sum
        categoryorder=respdesc;

    xaxis label="Estimated Revenue (Quantity x Price)";
run;


title "Top 10 Products by Estimated Revenue";

proc print data=work.prod_rev(obs=10) noobs;
run;


title "Price vs Quantity Sold";

proc sgplot data=work.eda;
    scatter x=Price y=QtySold_Model / transparency=0.8;
    reg x=Price y=QtySold_Model;

    xaxis label="Price";
    yaxis label="Quantity Sold";
run;


proc sql;
    create table work.heat as
    select
        Product,
        Weekday_Num,
        mean(QtySold_Model) as Avg_Qty
    from work.eda
    group by Product, Weekday_Num;
quit;


title "Average Quantity Sold by Product and Weekday";

proc sgplot data=work.heat;
    heatmapparm
        x=Weekday_Num
        y=Product
        colorresponse=Avg_Qty /
        colormodel=(white lightblue navy);

    xaxis label="Day of Week";
    yaxis label="Product";

    format Weekday_Num wkd.;
run;


title "Correlation Matrix";

proc corr data=work.eda
    pearson
    plots=matrix(histogram nvar=all);

    var QtySold_Model
        Price
        Advertised
        Holiday
        Weekend
        Revenue;
run;


title;

ods graphics off;
