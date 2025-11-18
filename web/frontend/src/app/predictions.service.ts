import { Injectable } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { BehaviorSubject, Observable } from 'rxjs';
import { environment } from './../environments/environment';


export interface Predictions {
  [k: string]: {
    predicted?: number;  // For backward compatibility
    predicted_temp?: number;
    predicted_rain_mm?: number;
    actual?: number | null;  // For backward compatibility
    actual_temp?: number | null;
    actual_rain_mm?: number | null;
  }
}

@Injectable({
  providedIn: 'root'
})
export class PredictionsService {

  public $predictions = new BehaviorSubject<Predictions>({})
  constructor(private http: HttpClient) { }

  public getPredictions(targetDate: string, days: number = 1): void {
    this.http.get<Predictions>(`${environment.apiUrl}/predictions`, { 
      params: { 
        target_date: targetDate,
        days: days.toString()
      }
    }).subscribe(data => {
      this.$predictions.next(data)
    })
  }
}
