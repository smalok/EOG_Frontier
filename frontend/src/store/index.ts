import { configureStore } from "@reduxjs/toolkit";
import {
  useDispatch,
  useSelector,
  type TypedUseSelectorHook,
} from "react-redux";
import clinicalReducer from "@/store/clinicalSlice";
import telemetryReducer from "@/store/telemetrySlice";

export function makeStore() {
  return configureStore({
    reducer: {
      telemetry: telemetryReducer,
      clinical: clinicalReducer,
    },
  });
}

export type AppStore = ReturnType<typeof makeStore>;
export type RootState = ReturnType<AppStore["getState"]>;
export type AppDispatch = AppStore["dispatch"];

export const useAppDispatch: () => AppDispatch = useDispatch;
export const useAppSelector: TypedUseSelectorHook<RootState> = useSelector;
