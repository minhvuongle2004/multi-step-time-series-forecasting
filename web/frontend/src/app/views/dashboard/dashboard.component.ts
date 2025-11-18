import { Component, OnInit, ViewChild } from '@angular/core';
import { UntypedFormControl, UntypedFormGroup } from '@angular/forms';

import { DashboardChartsData, IChartProps } from './dashboard-charts-data';
import { Predictions, PredictionsService } from "../../predictions.service"
import * as moment from 'moment';
import { Subject } from 'rxjs';
import { ChartjsComponent } from '@coreui/angular-chartjs';

export interface TableRow {
  time: string;
  predicted: number;
  actual: number | null;
  error: number | null;
  predicted_rain?: number;
  actual_rain?: number | null;
  rain_error?: number | null;
}

@Component({
  templateUrl: 'dashboard.component.html',
  styleUrls: ['dashboard.component.scss']
})
export class DashboardComponent implements OnInit {
  @ViewChild(ChartjsComponent, { static: true })
  predChart!: ChartjsComponent;

  constructor(private chartsData: DashboardChartsData, private predictionsApi: PredictionsService) {
  }

  public mainChart: IChartProps = {};
  public chart: Array<IChartProps> = [];

  public predicted: number[] = [];
  public actual: number[] = [];
  public predictedRain: number[] = [];
  public actualRain: number[] = [];

  public tableRows$ = new Subject<TableRow[]>();
  
  public endDate: moment.Moment = moment().add(3, "days"); // Add more future days
  public startDate: moment.Moment =  moment().subtract(30, "days");
  public datesLabel: string = `${this.startDate.format("YYYY/MM/DD")} ~ ${this.endDate.format("YYYY/MM/DD")}`;
  public selectedDate!: string;
  public useCelsius: boolean = false;
  public viewMode: 'temperature' | 'rain' = 'temperature';
  
  getAccuracyLevel(): { level: string; color: string; message: string } {
    if (!this.selectedDate) {
      return { level: '', color: '', message: '' };
    }
    
    const today = moment().startOf('day');
    const selected = moment(this.selectedDate).startOf('day');
    const daysDiff = selected.diff(today, 'days');
    
    if (daysDiff < 0) {
      // Past date
      return { level: 'Lịch sử', color: 'info', message: 'Dựa trên dữ liệu lịch sử thực tế' };
    } else if (daysDiff === 0) {
      // Today
      return { level: 'Rất chính xác', color: 'success', message: 'Dựa trên dữ liệu lịch sử 7 ngày trước (độ chính xác cao nhất)' };
    } else if (daysDiff === 1) {
      // Tomorrow
      return { level: 'Chính xác', color: 'warning', message: 'Kết hợp dữ liệu lịch sử và dự báo (độ chính xác trung bình)' };
    } else {
      // Day after tomorrow
      return { level: 'Tương đối', color: 'danger', message: 'Chủ yếu dựa trên dự báo (độ chính xác thấp hơn)' };
    }
  }


  ngOnInit(): void {
    this.initCharts();

    this.predictionsApi.$predictions.subscribe(data => {
      // Always use only first 24 hours
      const keys = Object.keys(data).slice(0, 24);
      
      // Handle backward compatibility: use predicted/actual if predicted_temp not available
      this.predicted = keys.map(k => data[k].predicted_temp ?? data[k].predicted ?? 0);
      this.actual = keys.map(k => data[k].actual_temp ?? data[k].actual).filter(i => i !== null && i !== undefined) as number[];
      
      // Handle rain data (only first 24 hours)
      this.predictedRain = keys.map(k => data[k].predicted_rain_mm ?? 0);
      this.actualRain = keys.map(k => data[k].actual_rain_mm).filter(i => i !== null && i !== undefined) as number[];
      
      const tableRows = this.toTableRows(data);
      this.tableRows$.next(tableRows);
      
      if (this.viewMode === 'temperature') {
        this.chartsData.initMainChart(tableRows, this.useCelsius);
      } else {
        this.chartsData.initRainChart(tableRows);
      }
    })
  }

  private getLabelText(label: string): string {
    const hour = label.slice(0,2)
    let hourValue = Number(hour);
    const suffix = (hourValue >= 12) ? "pm" : "am";
    if (hourValue > 12) {
      hourValue = hourValue - 12;
    }
    let labelTxt = `${hourValue} ${suffix}`;
    if (labelTxt == "0 am") {
      labelTxt = "12 am";
    }
    return labelTxt
  }

  private fahrenheitToCelsius(f: number): number {
    return Math.round((f - 32) * 5 / 9);
  }

  private celsiusToFahrenheit(c: number): number {
    return Math.round(c * 9 / 5 + 32);
  }

  private convertTemperature(temp: number | null): number | null {
    if (temp === null) return null;
    return this.useCelsius ? this.fahrenheitToCelsius(temp) : temp;
  }

  private toTableRows(predictions: Predictions): TableRow[] {
    // Always show only first 24 hours (same as temperature predictions)
    const keys = Object.keys(predictions).slice(0, 24);
    
    return keys.map(datetime => {
      const time = datetime.slice(-8)
      const timeLabel = this.getLabelText(time);
      
      // Temperature data (with backward compatibility)
      const actualTemp = this.convertTemperature(predictions[datetime].actual_temp ?? predictions[datetime].actual ?? null);
      const predictedTemp = this.convertTemperature(predictions[datetime].predicted_temp ?? predictions[datetime].predicted ?? null);
      let error = null;
      if (actualTemp !== null && predictedTemp !== null) {
        error = actualTemp - predictedTemp;
      }
      
      // Rain data
      const predictedRain = predictions[datetime].predicted_rain_mm ?? 0;
      const actualRain = predictions[datetime].actual_rain_mm ?? null;
      let rain_error = null;
      if (actualRain !== null && predictedRain !== null) {
        rain_error = Number((actualRain - predictedRain).toFixed(2));
      }
      
      return {
        time: timeLabel,
        predicted: predictedTemp || 0,
        actual: actualTemp,
        error,
        predicted_rain: Number(predictedRain.toFixed(2)),
        actual_rain: actualRain !== null ? Number(actualRain.toFixed(2)) : null,
        rain_error
      }
    });
  }

  initCharts(): void {
    this.mainChart = this.chartsData.mainChart;
  }

  changeSelectedDate(selectedDate: string): void {
    this.selectedDate = selectedDate;
    this.tableRows$.next([])
    if(this.predChart.chart){
      this.mainChart.data.datasets.forEach((ds: any) => {
        ds.data = [];
      })
      this.predChart.chart.update()
    }
    this.predictionsApi.getPredictions(selectedDate, 1) // Always 1 day (24 hours)
  }

  toggleTemperatureUnit(): void {
    this.useCelsius = !this.useCelsius;
    // Update display with current data (no need to reload from API)
    const currentData = this.predictionsApi.$predictions.getValue();
    if (Object.keys(currentData).length > 0) {
      const tableRows = this.toTableRows(currentData);
      this.tableRows$.next(tableRows);
      if (this.viewMode === 'temperature') {
        this.chartsData.initMainChart(tableRows, this.useCelsius);
      } else {
        this.chartsData.initRainChart(tableRows);
      }
      if (this.predChart.chart) {
        this.predChart.chart.update();
      }
    }
  }

  toggleViewMode(mode: 'temperature' | 'rain'): void {
    this.viewMode = mode;
    const currentData = this.predictionsApi.$predictions.getValue();
    if (Object.keys(currentData).length > 0) {
      const tableRows = this.toTableRows(currentData);
      this.tableRows$.next(tableRows);
      if (this.viewMode === 'temperature') {
        this.chartsData.initMainChart(tableRows, this.useCelsius);
      } else {
        this.chartsData.initRainChart(tableRows);
      }
      if (this.predChart.chart) {
        this.predChart.chart.update();
      }
    }
  }
}
