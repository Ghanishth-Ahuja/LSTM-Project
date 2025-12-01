import streamlit as st
import numpy as np
import pandas as pd
from pandas import DataFrame, Series, concat
from sklearn.preprocessing import MinMaxScaler
from keras.models import Sequential
from keras.layers import Dense, LSTM
import matplotlib.pyplot as plt

# -------------------------
# CONFIGURATION
# -------------------------
number_weeks = 20

# -------------------------
# ML FUNCTIONS
# -------------------------

def timeseries_to_supervised(data, lag=1):
    """Convert time series to supervised learning format"""
    df = DataFrame(data)
    columns = [df.shift(i) for i in range(1, lag+1)]
    columns.append(df)
    df = concat(columns, axis=1)
    df.fillna(0, inplace=True)
    return df

def difference(dataset, interval=1):
    """Apply differencing to make series stationary"""
    diff = []
    for i in range(interval, len(dataset)):
        value = dataset[i] - dataset[i - interval]
        diff.append(value)
    return Series(diff)

def inverse_difference(history, yhat, interval=1):
    """Reverse differencing transformation"""
    return yhat + history[-interval]

def fit_lstm(train, batch_size, nb_epoch, neurons):
    """Fit LSTM model on training data"""
    X, y = train[:, 0:-1], train[:, -1]
    X = X.reshape((X.shape[0], 1, X.shape[1]))

    model = Sequential()
    model.add(LSTM(neurons, input_shape=(1, X.shape[2])))
    model.add(Dense(1))
    model.compile(loss='mean_squared_error', optimizer='adam')

    model.fit(X, y, epochs=nb_epoch, batch_size=batch_size, verbose=0)
    return model

def forecast_lstm(model, batch_size, X):
    """Make a forecast with LSTM model"""
    X = X.reshape((1, 1, len(X)))
    yhat = model.predict(X, verbose=0)
    return yhat[0, 0]

# -------------------------
# ANALYSIS FUNCTIONS
# -------------------------

def detect_anomalies(series, threshold=2):
    """Detect anomalies using standard deviation method"""
    mean = series.mean()
    std = series.std()
    anomalies = []
    for idx, value in enumerate(series):
        z_score = abs((value - mean) / std)
        if z_score > threshold:
            anomalies.append(idx)
    return anomalies

def calculate_data_quality_score(series):
    """Calculate a simple data quality score (0-100)"""
    score = 100
    
    # Check for missing values
    if series.isnull().sum() > 0:
        score -= 20
    
    # Check for negative values (depends on context)
    if (series < 0).any():
        score -= 10
    
    # Check data length
    if len(series) < 20:
        score -= 20
    elif len(series) < 50:
        score -= 10
    
    # Check for variance (too stable might be unrealistic)
    cv = series.std() / series.mean() if series.mean() != 0 else 0
    if cv < 0.05:  # Very low variation
        score -= 15
    
    return max(0, score)

def get_trend_description(predictions):
    """Generate human-readable trend description"""
    start_val = predictions[0]
    end_val = predictions[-1]
    mid_val = predictions[len(predictions)//2]
    
    if end_val > start_val * 1.1:
        return "strong upward", "📈"
    elif end_val > start_val * 1.02:
        return "moderate upward", "📊"
    elif end_val < start_val * 0.9:
        return "strong downward", "📉"
    elif end_val < start_val * 0.98:
        return "moderate downward", "📊"
    else:
        return "stable", "➡️"

# -------------------------
# STREAMLIT UI
# -------------------------

st.set_page_config(page_title="LSTM Forecaster", page_icon="📈", layout="wide")

st.title("🔮 Intelligent LSTM Time Series Forecaster")
st.markdown("""
**Transform your historical data into actionable future insights**  
Upload your time series data and get AI-powered forecasts with business intelligence.
""")

# Sidebar - Industry Context
with st.sidebar:
    st.header("⚙️ Configuration")
    
    industry = st.selectbox(
        "What are you forecasting?",
        ["Sales Revenue", "Website Traffic", "Inventory Demand", 
         "Energy Consumption", "Stock Prices", "Customer Count", "Custom"],
        help="Select your use case for contextualized insights"
    )
    
    st.markdown("---")
    
    # Industry-specific tips
    tips = {
        "Sales Revenue": "💡 **Tip**: Look for seasonal patterns around holidays and quarters",
        "Website Traffic": "💡 **Tip**: Consider marketing campaigns and seasonal events",
        "Inventory Demand": "💡 **Tip**: Watch for trend changes that might indicate stockouts",
        "Energy Consumption": "💡 **Tip**: Temperature and seasonal changes heavily impact energy use",
        "Stock Prices": "💡 **Tip**: High volatility may reduce forecast reliability",
        "Customer Count": "💡 **Tip**: Look for growth patterns and saturation points"
    }
    
    if industry in tips:
        st.info(tips[industry])
    
    st.markdown("---")
    st.markdown("### 📊 About This Tool")
    st.markdown("""
    - **Model**: LSTM Neural Network
    - **Best for**: 20-200 data points
    - **Forecast**: 20 periods ahead
    - **Accuracy**: Depends on data patterns
    """)

# Main Content
uploaded_file = st.file_uploader(
    "📁 Upload your CSV file (Date, Value format)",
    type=["csv"],
    help="First column: Dates | Second column: Numeric values"
)

if uploaded_file:
    try:
        # Read data
        series = pd.read_csv(
            uploaded_file,
            header=0,
            parse_dates=[0],
            index_col=0
        ).squeeze()
        
        st.success(f"✅ File uploaded successfully! Found {len(series)} data points.")
        
        # -------------------------
        # DATA QUALITY ANALYSIS
        # -------------------------
        col1, col2, col3, col4 = st.columns(4)
        
        quality_score = calculate_data_quality_score(series)
        anomalies = detect_anomalies(series)
        
        with col1:
            st.metric("Data Points", len(series))
        with col2:
            st.metric("Data Quality", f"{quality_score}/100")
        with col3:
            st.metric("Mean Value", f"{series.mean():.2f}")
        with col4:
            st.metric("Std Deviation", f"{series.std():.2f}")
        
        # Anomaly warning
        if anomalies:
            st.warning(f"⚠️ Found {len(anomalies)} unusual data points that may affect forecast accuracy")
        
        # -------------------------
        # INPUT DATA VISUALIZATION
        # -------------------------
        st.subheader("📊 Historical Data")
        
        fig1, ax1 = plt.subplots(figsize=(10, 4))
        ax1.plot(series.index, series.values, marker='o', linestyle='-', linewidth=2, markersize=4)
        
        # Highlight anomalies
        if anomalies:
            anomaly_dates = series.index[anomalies]
            anomaly_values = series.values[anomalies]
            ax1.scatter(anomaly_dates, anomaly_values, color='red', s=100, zorder=5, label='Anomalies')
            ax1.legend()
        
        ax1.set_xlabel("Date", fontsize=12)
        ax1.set_ylabel("Value", fontsize=12)
        ax1.set_title("Historical Time Series Data", fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()
        st.pyplot(fig1)
        
        # -------------------------
        # MODEL TRAINING
        # -------------------------
        st.subheader("🤖 Model Training")
        
        with st.spinner("Training LSTM neural network... This may take a moment."):
            # Log transform
            series_log = np.log(series)
            raw_values = series_log.values

            # Differencing
            diff_values = difference(raw_values, 1)

            # Supervised framing
            supervised = timeseries_to_supervised(diff_values, 1)
            supervised_values = supervised.values

            # Train on entire dataset
            train = supervised_values[:]

            # Fit Model
            lstm_model = fit_lstm(train, batch_size=1, nb_epoch=20, neurons=7)

            # Generate Predictions
            predictions = []
            for i in range(number_weeks):
                X = train[i, 0:-1]
                yhat = forecast_lstm(lstm_model, 1, X)
                yhat = inverse_difference(raw_values, yhat, number_weeks + 1 - i)
                predictions.append(np.exp(yhat))
        
        st.success("✅ Model training completed!")
        
        # -------------------------
        # FORECAST INSIGHTS
        # -------------------------
        st.subheader("🎯 Forecast Summary")
        
        trend_desc, trend_icon = get_trend_description(predictions)
        peak_week = predictions.index(max(predictions)) + 1
        low_week = predictions.index(min(predictions)) + 1
        avg_change = (predictions[-1] - predictions[0]) / number_weeks
        total_forecast = sum(predictions)
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                "Trend Direction", 
                trend_desc.title(),
                help="Overall direction of the forecast"
            )
            st.markdown(f"<h1 style='text-align: center;'>{trend_icon}</h1>", unsafe_allow_html=True)
        
        with col2:
            st.metric(
                "Avg Period Change",
                f"{avg_change:.2f}",
                help="Average change per time period"
            )
        
        with col3:
            st.metric(
                "Peak Period",
                f"Week {peak_week}",
                help="When the highest value is expected"
            )
        
        with col4:
            st.metric(
                "Total Forecast",
                f"{total_forecast:.2f}",
                help="Sum of all predicted values"
            )
        
        # -------------------------
        # PLAIN ENGLISH INSIGHTS
        # -------------------------
        st.info(f"""
        📈 **Key Insights for Your {industry}:**
        
        - Your forecast shows a **{trend_desc}** trend over the next {number_weeks} periods
        - Peak expected in **Week {peak_week}** with value {max(predictions):.2f}
        - Lowest point in **Week {low_week}** with value {min(predictions):.2f}
        - Overall change: **{((predictions[-1]/predictions[0] - 1) * 100):.1f}%** from start to end
        """)
        
        # -------------------------
        # SCENARIO PLANNING
        # -------------------------
        st.subheader("🎯 Scenario Planning")
        st.markdown("Model best-case and worst-case scenarios by adjusting the forecast")
        
        adjustment = st.slider(
            "Adjust forecast by percentage",
            min_value=-50,
            max_value=50,
            value=0,
            step=5,
            help="Simulate optimistic (+) or pessimistic (-) scenarios"
        )
        
        if adjustment != 0:
            adjusted_predictions = [p * (1 + adjustment/100) for p in predictions]
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric(
                    "Base Case Total",
                    f"{total_forecast:.2f}",
                    help="Original forecast"
                )
            
            with col2:
                st.metric(
                    f"Adjusted Total ({'+' if adjustment > 0 else ''}{adjustment}%)",
                    f"{sum(adjusted_predictions):.2f}",
                    delta=f"{sum(adjusted_predictions) - total_forecast:.2f}",
                    help="Scenario-adjusted forecast"
                )
            
            with col3:
                impact = sum(adjusted_predictions) - total_forecast
                st.metric(
                    "Impact",
                    f"{impact:.2f}",
                    help="Difference from base case"
                )
        
        # -------------------------
        # PREDICTIONS TABLE & GRAPH
        # -------------------------
        st.subheader("📋 Detailed Predictions")
        
        # Create predictions dataframe
        pred_df = pd.DataFrame({
            "Period": list(range(1, number_weeks + 1)),
            "Predicted Value": [f"{p:.2f}" for p in predictions]
        })
        
        if adjustment != 0:
            pred_df["Adjusted Value"] = [f"{p * (1 + adjustment/100):.2f}" for p in predictions]
        
        st.dataframe(pred_df, use_container_width=True)
        
        # -------------------------
        # PREDICTION VISUALIZATION
        # -------------------------
        st.subheader("📈 Forecast Visualization")
        
        fig2, ax2 = plt.subplots(figsize=(12, 6))
        
        # Base predictions
        ax2.plot(
            range(1, number_weeks + 1),
            predictions,
            marker='o',
            linestyle='-',
            linewidth=2,
            markersize=6,
            label='Base Forecast',
            color='#1f77b4'
        )
        
        # Adjusted predictions if applicable
        if adjustment != 0:
            adjusted_predictions = [p * (1 + adjustment/100) for p in predictions]
            ax2.plot(
                range(1, number_weeks + 1),
                adjusted_predictions,
                marker='s',
                linestyle='--',
                linewidth=2,
                markersize=6,
                label=f'Adjusted Forecast ({adjustment:+d}%)',
                color='#ff7f0e'
            )
        
        # Mark peak and low
        ax2.scatter([peak_week], [max(predictions)], color='green', s=200, zorder=5, marker='^', label='Peak')
        ax2.scatter([low_week], [min(predictions)], color='red', s=200, zorder=5, marker='v', label='Low')
        
        ax2.set_xlabel("Period (Weeks)", fontsize=12, fontweight='bold')
        ax2.set_ylabel("Predicted Value", fontsize=12, fontweight='bold')
        ax2.set_title(f"{industry} Forecast - Next {number_weeks} Periods", fontsize=14, fontweight='bold')
        ax2.legend(loc='best', fontsize=10)
        ax2.grid(True, alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig2)
        
        # -------------------------
        # RECOMMENDATIONS
        # -------------------------
        st.subheader("💡 Actionable Recommendations")
        
        if trend_desc == "strong upward":
            st.success(f"""
            **Growth Opportunity Detected:**
            - Prepare for {((predictions[-1]/predictions[0] - 1) * 100):.1f}% increase in demand
            - Consider scaling resources before Week {peak_week}
            - Monitor inventory/capacity to avoid stockouts
            """)
        elif trend_desc == "strong downward":
            st.warning(f"""
            **Declining Trend Detected:**
            - Prepare for {abs((predictions[-1]/predictions[0] - 1) * 100):.1f}% decrease
            - Review pricing, marketing, or operational strategies
            - Consider cost optimization measures
            """)
        else:
            st.info(f"""
            **Stable Trend Detected:**
            - Maintain current resource levels
            - Focus on operational efficiency
            - Monitor for unexpected changes
            """)
        
        # -------------------------
        # EXPORT OPTIONS
        # -------------------------
        st.subheader("💾 Export Results")
        
        csv = pred_df.to_csv(index=False)
        st.download_button(
            label="📥 Download Predictions as CSV",
            data=csv,
            file_name=f"forecast_{industry.lower().replace(' ', '_')}.csv",
            mime="text/csv"
        )
        
    except Exception as e:
        st.error(f"❌ Error processing file: {str(e)}")
        st.info("""
        **Please ensure your CSV file has:**
        - First column: Dates (any standard format)
        - Second column: Numeric values
        - Header row with column names
        
        Example format:
        ```
        Date,Value
        2023-01-01,1500
        2023-01-08,1620
        ```
        """)

else:
    # Landing page instructions
    st.info("""
    ### 📝 How to Use This Tool:
    
    1. **Prepare Your Data**: Ensure you have a CSV file with dates and values
    2. **Upload**: Click the file uploader above and select your CSV
    3. **Review**: Check the data quality metrics and historical visualization
    4. **Analyze**: Examine the AI-generated forecast and insights
    5. **Plan**: Use scenario planning to test different assumptions
    6. **Act**: Download results and implement recommendations
    
    ### ✨ What Makes This Different:
    
    - **Business Context**: Industry-specific insights, not just numbers
    - **Data Quality Analysis**: Know if your forecast is reliable
    - **Plain English**: Understand results without technical jargon
    - **Scenario Planning**: Test what-if scenarios for better decisions
    - **Actionable Recommendations**: Get specific next steps
    
    ### 📊 Sample Use Cases:
    
    - **Retail**: Forecast next month's sales to optimize inventory
    - **SaaS**: Predict user growth for capacity planning
    - **Finance**: Project revenue for budgeting and investor reports
    - **Operations**: Anticipate demand for staffing decisions
    """)
    
    # Show sample data format
    with st.expander("📄 View Sample Data Format"):
        sample_data = pd.DataFrame({
            'Date': ['2023-01-01', '2023-01-08', '2023-01-15', '2023-01-22'],
            'Value': [1500, 1620, 1580, 1710]
        })
        st.dataframe(sample_data, use_container_width=True)
        st.caption("Your CSV should follow this format: Date column and Value column")