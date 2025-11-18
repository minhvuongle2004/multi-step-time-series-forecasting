import { Injectable } from '@angular/core';
import { getStyle, hexToRgba } from '@coreui/utils/src';
import { Predictions } from 'src/app/predictions.service';
import { TableRow } from './dashboard.component';

export interface IChartProps {
  data?: any;
  labels?: any;
  options?: any;
  colors?: any;
  type?: any;
  legend?: any;

  [propName: string]: any;
}

@Injectable({
  providedIn: 'any'
})
export class DashboardChartsData {
  public mainChart: IChartProps = {};
  public predicted: number[] = [];
  public actual: number[] = [];


  initMainChart(data: TableRow[], useCelsius: boolean = false) {
    const styleActual = '#20a8d8';
    const stylePredicted = '#f86c6b';
    const stylePredictedBg = hexToRgba(getStyle('--cui-info'), 10) ?? '#20a8d8';

    this.predicted = data.map(d => d.predicted)
    this.actual = data.map(d => d.actual).filter(d => !!d) as number[];
    this.mainChart['elements'] = data.length;
    this.mainChart['Predicted'] = this.predicted;
    this.mainChart['Actual'] = this.actual;

    let labels: string[] = data.map(d => d.time);

    const colors = [
      {
        // stylePredicted
        backgroundColor: stylePredictedBg,
        borderColor: stylePredicted,
        borderDash: [5, 5],
        pointHoverBackgroundColor: stylePredicted,
        fill: "+1",
      },
      {
        // styleActual
        backgroundColor: 'transparent',
        borderColor: styleActual,
        pointHoverBackgroundColor: '#fff',
        fill: true
      },
    ];

    const datasets = [
      {
        data: this.mainChart['Predicted'],
        label: 'Dự báo',
        ...colors[0]
      },
      {
        data: this.mainChart['Actual'],
        label: 'Thực tế',
        ...colors[1]
      }
    ];
    // if(this.mainChart["Actual"].length > 0) {
    //   datasets.push(
        
    //   )
    // }

    const plugins = {
      legend: {
        display: true,
        position: "top"
      },
      tooltip: {
        callbacks: {
          labelColor: function(context: any) {
            return {
              backgroundColor: context.dataset.borderColor
            };
          }
        }
      }
    };

    const options = {
      maintainAspectRatio: false,
      plugins,
      scales: {
        x: {
          grid: {
            drawOnChartArea: true
          }
        },
        y: {
          beginAtZero: true,
          max: useCelsius ? 40 : 100,
          ticks: {
            callback: (val: string, _index: number, _ticks: unknown) => {
              return `${val} ${useCelsius ? '°C' : '°F'}`
            },
            maxTicksLimit: 20,
            stepSize: useCelsius ? 2 : 5
          }
        }
      },
      elements: {
        line: {
          tension: 0
        },
        point: {
          radius: 0,
          hitRadius: 10,
          hoverRadius: 4,
          hoverBorderWidth: 3
        }
      }
    };

    this.mainChart.type = 'line';
    this.mainChart.options = options;
    this.mainChart.data = {
      datasets,
      labels
    };
  }

  initRainChart(data: TableRow[]) {
    const stylePredicted = '#4dabf7';  // Blue for predicted rain
    const styleActual = '#28a745';     // Green for actual rain (different from predicted)
    const stylePredictedBg = hexToRgba('#4dabf7', 30) ?? '#4dabf7';
    const styleActualBg = hexToRgba('#28a745', 30) ?? '#28a745';

    const predicted = data.map(d => d.predicted_rain ?? 0);
    const actual = data.map(d => d.actual_rain).filter(d => d !== null && d !== undefined) as number[];

    this.mainChart['elements'] = data.length;
    this.mainChart['Predicted'] = predicted;
    this.mainChart['Actual'] = actual;

    let labels: string[] = data.map(d => d.time);

    const datasets = [
      {
        data: predicted,
        label: 'Dự báo (mm)',
        backgroundColor: stylePredictedBg,
        borderColor: stylePredicted,
        borderWidth: 2
      }
    ];

    if (actual.length > 0) {
      datasets.push({
        data: actual,
        label: 'Thực tế (mm)',
        backgroundColor: styleActualBg,
        borderColor: styleActual,
        borderWidth: 2
      });
    }

    const plugins = {
      legend: {
        display: true,
        position: "top"
      },
      tooltip: {
        callbacks: {
          label: function(context: any) {
            return `${context.dataset.label}: ${context.parsed.y.toFixed(2)} mm`;
          },
          labelColor: function(context: any) {
            return {
              backgroundColor: context.dataset.borderColor
            };
          }
        }
      }
    };

    const options = {
      maintainAspectRatio: false,
      plugins,
      scales: {
        x: {
          grid: {
            drawOnChartArea: true
          }
        },
        y: {
          beginAtZero: true,
          ticks: {
            callback: (val: string) => {
              return `${val} mm`
            },
            maxTicksLimit: 15
          }
        }
      }
    };

    this.mainChart.type = 'bar';
    this.mainChart.options = options;
    this.mainChart.data = {
      datasets,
      labels
    };
  }

}
